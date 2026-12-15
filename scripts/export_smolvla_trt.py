"""Export SmolVLA (B-rel) into 3 static-shape ONNX subgraphs and compile NVIDIA
TensorRT 10.7 BF16 & FP16 .plan engines:
  1. siglip_b2.onnx              : [2, 3, 512, 512] -> [2, 64, 960]
  2. vlm_prefix_135.onnx         : img_embs[2, 64, 960], state_pad[1, 32] -> kv_k/kv_v[16, 1, 135, 5, 64]
  3. action_expert_step_135.onnx : x_t[1, 50, 32], time_emb[1, 50, 720], kv_k, kv_v -> v_t[1, 50, 32]

Also exports smolvla_constants.pt so runtime inference requires ZERO HuggingFace/LeRobot model weights.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from _env import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_BENCHMARKS_DIR,
    attach_policy_code_dir,
    register_cuda_and_trt_libs,
)

DEFAULT_TASK = "Pick and place micro component"
MM = np.array([1e-3, 1e-3, 1e-3, 1.0], dtype=np.float64)


def make_rope_cos_sin_cpu(positions: torch.Tensor, head_dim: int, max_wavelength: float = 10_000.0):
    d_half = head_dim // 2
    freq_exp = (2.0 / head_dim) * torch.arange(d_half, dtype=torch.float32)
    timescale = max_wavelength ** freq_exp
    radians = positions[..., None].to(torch.float32) / timescale[None, None, :]
    radians = radians[..., None, :]
    return torch.cos(radians), torch.sin(radians)


def apply_rope_onnx(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d_half = x.shape[-1] // 2
    x1, x2 = x[..., :d_half], x[..., d_half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def gqa_attn_onnx(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, add_mask: torch.Tensor | None) -> torch.Tensor:
    """Clean ONNX-opset-17 GQA attention (triggers TensorRT 10.7 Myelin fMHA fusion)."""
    b, lq, hq, d = q.shape
    lk, hkv = k.shape[1], k.shape[2]
    groups = hq // hkv
    if groups > 1:
        k = k.unsqueeze(3).expand(b, lk, hkv, groups, d).reshape(b, lk, hq, d)
        v = v.unsqueeze(3).expand(b, lk, hkv, groups, d).reshape(b, lk, hq, d)
    qt = q.transpose(1, 2)
    kt = k.transpose(1, 2)
    vt = v.transpose(1, 2)
    scores = torch.matmul(qt, kt.transpose(-2, -1)) * (d ** -0.5)
    if add_mask is not None:
        scores = scores + add_mask
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, vt)
    return out.transpose(1, 2).reshape(b, lq, hq * d)


def compute_exact_siglip_pos_ids_cpu(emb_mod) -> torch.Tensor:
    num_side = emb_mod.num_patches_per_side
    boundaries = torch.arange(1 / num_side, 1.0, 1 / num_side)
    h_idx = torch.arange(32, dtype=torch.float32)
    w_idx = torch.arange(32, dtype=torch.float32)
    frac_h = torch.clamp(h_idx[None, :] * (1.0 / 32.0), max=(1.0 - 1e-6)).to(torch.bfloat16)
    frac_w = torch.clamp(w_idx[None, :] * (1.0 / 32.0), max=(1.0 - 1e-6)).to(torch.bfloat16)
    bh = torch.bucketize(frac_h, boundaries, right=True)
    bw = torch.bucketize(frac_w, boundaries, right=True)
    return (bh[:, :, None] * num_side + bw[:, None, :]).reshape(1, -1)


class SiglipExportModule(nn.Module):
    """ONNX-clean batched 2-camera SigLIP + Connector + exact BF16-matched sqrt(960) scaling."""

    def __init__(self, vlm_model):
        super().__init__()
        vm = vlm_model.vision_model
        with torch.no_grad():
            pos_ids = compute_exact_siglip_pos_ids_cpu(vm.embeddings)
            pe_exact = vm.embeddings.position_embedding(pos_ids).detach().float().clone()
            scale_val = float(torch.tensor(math.sqrt(vlm_model.text_model.config.hidden_size), dtype=torch.bfloat16).float().item())
        self.patch_embedding = vm.embeddings.patch_embedding.float()
        self.register_buffer("pos_emb_const", pe_exact)
        self.register_buffer("emb_scale", torch.tensor(scale_val, dtype=torch.float32))
        self.encoder_layers = vm.encoder.layers.float()
        self.post_layernorm = vm.post_layernorm.float()
        self.connector = vlm_model.connector.float()

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        h = self.patch_embedding(pixel_values).flatten(2).transpose(1, 2) + self.pos_emb_const
        for layer in self.encoder_layers:
            res = h
            x = layer.layer_norm1(h)
            sa = layer.self_attn
            b, s, e = x.shape
            nh, hd = sa.num_heads, sa.head_dim
            q = sa.q_proj(x).view(b, s, nh, hd).transpose(1, 2)
            k = sa.k_proj(x).view(b, s, nh, hd).transpose(1, 2)
            v = sa.v_proj(x).view(b, s, nh, hd).transpose(1, 2)
            w = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * sa.scale, dim=-1)
            att = torch.matmul(w, v).transpose(1, 2).reshape(b, s, e)
            h = res + sa.out_proj(att)
            h = h + layer.mlp(layer.layer_norm2(h))
        h = self.post_layernorm(h)
        sf = self.connector.scale_factor
        bsz, seq, dim = h.shape
        side = int(math.isqrt(seq))
        h = h.view(bsz, side, side, dim)
        h = h.view(bsz, side, side // sf, dim * sf).permute(0, 2, 1, 3)
        h = h.reshape(bsz, side // sf, side // sf, dim * sf * sf).permute(0, 2, 1, 3)
        h = h.reshape(bsz, seq // (sf * sf), dim * sf * sf)
        h = self.connector.modality_projection(h)
        return h * self.emb_scale


class VlmPrefixExportModule(nn.Module):
    """ONNX-clean 16-layer compacted VLM prefix (135 tokens) + odd-layer KV pre-projection."""

    def __init__(self, policy, lang_emb_valid: torch.Tensor, prefix_add_mask: torch.Tensor,
                 prefix_cos: torch.Tensor, prefix_sin: torch.Tensor):
        super().__init__()
        vwe = policy.model.vlm_with_expert
        self.vlm_layers = vwe.get_vlm_model().text_model.layers.float()
        self.expert_layers = vwe.lm_expert.layers.float()
        self.state_proj = policy.model.state_proj.float()
        self.self_attn_every_n = vwe.self_attn_every_n_layers
        self.head_dim = vwe.vlm.config.text_config.head_dim
        self.num_layers = len(self.vlm_layers)
        self.register_buffer("lang_emb_valid", lang_emb_valid.float())
        self.register_buffer("prefix_add_mask", prefix_add_mask.float())
        self.register_buffer("prefix_cos", prefix_cos.float())
        self.register_buffer("prefix_sin", prefix_sin.float())

    def forward(self, img_embs: torch.Tensor, state_pad: torch.Tensor):
        cam1 = img_embs[0:1]
        cam2 = img_embs[1:2]
        st_e = self.state_proj(state_pad).unsqueeze(1)
        hidden = torch.cat([cam1, cam2, self.lang_emb_valid, st_e], dim=1)

        ks, vs = [], []
        for lidx in range(self.num_layers):
            layer = self.vlm_layers[lidx]
            h = layer.input_layernorm(hidden)
            q = layer.self_attn.q_proj(h).view(1, 135, 15, self.head_dim)
            k = layer.self_attn.k_proj(h).view(1, 135, 5, self.head_dim)
            v = layer.self_attn.v_proj(h).view(1, 135, 5, self.head_dim)
            q = apply_rope_onnx(q, self.prefix_cos, self.prefix_sin)
            k = apply_rope_onnx(k, self.prefix_cos, self.prefix_sin)

            if self.self_attn_every_n > 0 and (lidx % self.self_attn_every_n != 0):
                el = self.expert_layers[lidx]
                k_flat = k.reshape(1, 135, 5 * self.head_dim)
                v_flat = v.reshape(1, 135, 5 * self.head_dim)
                ek = el.self_attn.k_proj(k_flat).view(1, 135, 5, self.head_dim)
                ev = el.self_attn.v_proj(v_flat).view(1, 135, 5, self.head_dim)
                ks.append(ek)
                vs.append(ev)
            else:
                ks.append(k)
                vs.append(v)

            if lidx + 1 < self.num_layers:
                att_out = gqa_attn_onnx(q, k, v, self.prefix_add_mask)
                out = layer.self_attn.o_proj(att_out) + hidden
                hidden = out + layer.mlp(layer.post_attention_layernorm(out))

        return torch.stack(ks, dim=0), torch.stack(vs, dim=0)


class ActionExpertStepExportModule(nn.Module):
    """ONNX-clean single Flow-Matching denoising step over compacted 135-token pre-projected KV."""

    def __init__(self, policy, full_self_add_mask: torch.Tensor,
                 self_cos: torch.Tensor, self_sin: torch.Tensor,
                 cross_cos: torch.Tensor, cross_sin: torch.Tensor):
        super().__init__()
        vwe = policy.model.vlm_with_expert
        self.expert_layers = vwe.lm_expert.layers.float()
        self.final_norm = vwe.lm_expert.norm.float()
        self.action_in_proj = policy.model.action_in_proj.float()
        self.action_time_mlp_in = policy.model.action_time_mlp_in.float()
        self.action_time_mlp_out = policy.model.action_time_mlp_out.float()
        self.action_out_proj = policy.model.action_out_proj.float()
        self.self_attn_every_n = vwe.self_attn_every_n_layers
        self.head_dim = vwe.vlm.config.text_config.head_dim
        self.num_layers = len(self.expert_layers)
        self.register_buffer("full_self_add_mask", full_self_add_mask.float())
        self.register_buffer("self_cos", self_cos.float())
        self.register_buffer("self_sin", self_sin.float())
        self.register_buffer("cross_cos", cross_cos.float())
        self.register_buffer("cross_sin", cross_sin.float())

    def forward(self, x_t: torch.Tensor, time_emb: torch.Tensor,
                kv_k: torch.Tensor, kv_v: torch.Tensor) -> torch.Tensor:
        a_emb = self.action_in_proj(x_t)
        hidden = self.action_time_mlp_out(F.silu(self.action_time_mlp_in(torch.cat([a_emb, time_emb], dim=2))))

        for lidx in range(self.num_layers):
            el = self.expert_layers[lidx]
            h = el.input_layernorm(hidden)
            q = el.self_attn.q_proj(h).view(1, 50, 15, self.head_dim)
            if self.self_attn_every_n > 0 and (lidx % self.self_attn_every_n == 0):
                k = el.self_attn.k_proj(h).view(1, 50, 5, self.head_dim)
                v = el.self_attn.v_proj(h).view(1, 50, 5, self.head_dim)
                q = apply_rope_onnx(q, self.self_cos, self.self_sin)
                k = apply_rope_onnx(k, self.self_cos, self.self_sin)
                k_all = torch.cat([kv_k[lidx], k], dim=1)
                v_all = torch.cat([kv_v[lidx], v], dim=1)
                att_out = gqa_attn_onnx(q, k_all, v_all, self.full_self_add_mask)
            else:
                q = apply_rope_onnx(q, self.cross_cos, self.cross_sin)
                att_out = gqa_attn_onnx(q, kv_k[lidx], kv_v[lidx], None)
            out = el.self_attn.o_proj(att_out) + hidden
            hidden = out + el.mlp(el.post_attention_layernorm(out))

        return self.action_out_proj(self.final_norm(hidden))


def export_onnx_model(mod: nn.Module, inputs, out_path: Path, in_names, out_names):
    t0 = time.perf_counter()
    torch.onnx.export(
        mod.eval(),
        inputs,
        str(out_path),
        input_names=in_names,
        output_names=out_names,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    dt = time.perf_counter() - t0
    sz_mb = out_path.stat().st_size / (1024 ** 2)
    print(f"Exported ONNX {out_path.name}: {sz_mb:.1f} MB in {dt:.1f}s")
    return sz_mb, dt


def build_trt_engine(trt, onnx_path: Path, engine_path: Path, precision: str):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        ok = parser.parse(f.read())
    if not ok:
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"ONNX parse failed for {onnx_path.name}: {errs}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "bf16":
        config.set_flag(trt.BuilderFlag.BF16)
    else:
        raise ValueError(precision)

    t0 = time.perf_counter()
    plan = builder.build_serialized_network(network, config)
    dt = time.perf_counter() - t0
    if plan is None:
        raise RuntimeError(f"TensorRT build failed for {onnx_path.name} ({precision})")
    engine_path.write_bytes(bytes(plan))
    sz_mb = engine_path.stat().st_size / (1024 ** 2)
    print(f"Built TRT 10.7 {precision.upper():4s} {engine_path.name}: {sz_mb:.1f} MB in {dt:.1f}s")
    return sz_mb, dt


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description="Export SmolVLA 3-subgraph ONNX models and build TensorRT 10.7 engines.")
    ap.add_argument("--ckpt-brel", type=Path, required=True)
    ap.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    ap.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    ap.add_argument("--policy-code-dir", type=str, default=None)
    ap.add_argument("--trt-root", type=str, default=None)
    ap.add_argument("--task", type=str, default=DEFAULT_TASK)
    args = ap.parse_args()

    attach_policy_code_dir(args.policy_code_dir)
    register_cuda_and_trt_libs(args.trt_root)
    import tensorrt as trt
    import smolvla_fp32  # noqa: F401
    import smolvla_rel
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import (
        OBS_LANGUAGE_ATTENTION_MASK,
        OBS_LANGUAGE_TOKENS,
        create_sinusoidal_pos_embedding,
        make_att_2d_masks,
    )

    onnx_dir = args.artifacts_dir / "smolvla_onnx"
    eng_dir = args.artifacts_dir / "smolvla_engines"
    const_path = args.artifacts_dir / "smolvla_constants.pt"
    build_log = args.benchmarks_dir / "phase2_trt_build.json"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    eng_dir.mkdir(parents=True, exist_ok=True)
    build_log.parent.mkdir(parents=True, exist_ok=True)

    policy = get_policy_class("smolvla").from_pretrained(str(args.ckpt_brel)).to("cpu").eval()
    pre, _ = make_pre_post_processors(policy.config, pretrained_path=str(args.ckpt_brel))

    val = np.load(args.artifacts_dir / "val10_frames.npz")
    b0 = pre({
        "observation.images.camera1": torch.from_numpy(np.ascontiguousarray(val["global_rgb"][0])).permute(2, 0, 1).float() / 255.0,
        "observation.images.camera2": torch.from_numpy(np.ascontiguousarray(val["wrist_right_rgb"][0])).permute(2, 0, 1).float() / 255.0,
        "observation.state": torch.tensor(np.asarray(val["state4"][0], np.float64) * MM, dtype=torch.float32),
        "task": args.task,
    })
    lt = b0[OBS_LANGUAGE_TOKENS].cpu()
    lm = b0[OBS_LANGUAGE_ATTENTION_MASK].cpu()
    n_valid_lang = int(lm.sum().item())
    assert n_valid_lang == 6, f"Unexpected valid lang tokens: {n_valid_lang}"
    lang_emb_full = policy.model.vlm_with_expert.embed_language_tokens(lt)
    lang_emb_valid = (lang_emb_full[:, :n_valid_lang, :] * math.sqrt(lang_emb_full.shape[-1])).float().contiguous()

    prefix_len = 135
    prefix_pad = torch.ones(1, prefix_len, dtype=torch.bool)
    prefix_att = torch.tensor([0] * (prefix_len - 1) + [1], dtype=torch.bool)[None, :]
    prefix_mask_bool = make_att_2d_masks(prefix_pad, prefix_att)
    prefix_add_mask = torch.where(prefix_mask_bool[:, None, :, :], 0.0, -1e4).float()
    prefix_cos, prefix_sin = make_rope_cos_sin_cpu(torch.arange(prefix_len)[None, :], 64)

    suffix_pad = torch.ones(1, 50, dtype=torch.bool)
    suffix_att = torch.ones(1, 50, dtype=torch.bool)
    full_self_bool = torch.cat([torch.ones(1, 50, prefix_len, dtype=torch.bool), make_att_2d_masks(suffix_pad, suffix_att)], dim=2)
    full_self_add_mask = torch.where(full_self_bool[:, None, :, :], 0.0, -1e4).float()
    self_cos, self_sin = make_rope_cos_sin_cpu(prefix_len + torch.arange(50)[None, :], 64)
    cross_cos, cross_sin = make_rope_cos_sin_cpu(torch.arange(50)[None, :], 64)

    num_steps = policy.model.config.num_steps
    dt = -1.0 / num_steps
    exp_h = policy.model.vlm_with_expert.expert_hidden_size
    dev_cuda = torch.device("cuda")
    time_embs = []
    for step in range(num_steps):
        t_tensor = torch.tensor([1.0 + step * dt], dtype=torch.float32, device=dev_cuda)
        te = create_sinusoidal_pos_embedding(t_tensor, exp_h, policy.model.config.min_period, policy.model.config.max_period, device=dev_cuda)
        time_embs.append(te[:, None, :].expand(1, 50, exp_h).cpu().float().contiguous())
    time_embs = torch.stack(time_embs, dim=0)
    torch.manual_seed(0)
    fixed_noise = policy.model.sample_noise((1, 50, 32), dev_cuda).cpu().float()
    rel_s = smolvla_rel._S
    torch.save({
        "time_embs": time_embs,
        "fixed_noise": fixed_noise,
        "state_mean": torch.tensor(rel_s["state_mean"], dtype=torch.float32),
        "state_std": torch.tensor(rel_s["state_std"], dtype=torch.float32) + 1e-8,
        "action_mean": torch.tensor(rel_s["action_mean"], dtype=torch.float32),
        "action_std": torch.tensor(rel_s["action_std"], dtype=torch.float32) + 1e-8,
        "delta_mean": torch.tensor(rel_s["delta_mean"], dtype=torch.float32),
        "delta_std": torch.tensor(rel_s["delta_std"], dtype=torch.float32) + 1e-8,
        "num_steps": num_steps,
        "dt": dt,
        "prefix_len": prefix_len,
    }, const_path)
    print(f"Saved runtime constants -> {const_path}")

    build_info = {"onnx": {}, "engines": {}}

    sig_mod = SiglipExportModule(policy.model.vlm_with_expert.get_vlm_model())
    p_sig = onnx_dir / "siglip_b2.onnx"
    sz, t = export_onnx_model(sig_mod, (torch.randn(2, 3, 512, 512),), p_sig, ["pixel_values"], ["img_embs"])
    build_info["onnx"]["siglip_b2"] = {"mb": round(sz, 2), "export_s": round(t, 2)}
    del sig_mod

    vlm_mod = VlmPrefixExportModule(policy, lang_emb_valid, prefix_add_mask, prefix_cos, prefix_sin)
    p_vlm = onnx_dir / "vlm_prefix_135.onnx"
    sz, t = export_onnx_model(vlm_mod, (torch.randn(2, 64, 960), torch.randn(1, 32)), p_vlm, ["img_embs", "state_pad"], ["kv_k", "kv_v"])
    build_info["onnx"]["vlm_prefix_135"] = {"mb": round(sz, 2), "export_s": round(t, 2)}
    del vlm_mod

    exp_mod = ActionExpertStepExportModule(policy, full_self_add_mask, self_cos, self_sin, cross_cos, cross_sin)
    p_exp = onnx_dir / "action_expert_step_135.onnx"
    sz, t = export_onnx_model(
        exp_mod,
        (torch.randn(1, 50, 32), torch.randn(1, 50, 720), torch.randn(16, 1, 135, 5, 64), torch.randn(16, 1, 135, 5, 64)),
        p_exp,
        ["x_t", "time_emb", "kv_k", "kv_v"],
        ["v_t"],
    )
    build_info["onnx"]["action_expert_step_135"] = {"mb": round(sz, 2), "export_s": round(t, 2)}
    del exp_mod, policy
    torch.cuda.empty_cache()

    for prec in ("bf16", "fp16"):
        build_info["engines"][prec] = {}
        for name, onnx_p in [
            ("siglip_b2", p_sig),
            ("vlm_prefix_135", p_vlm),
            ("action_expert_step_135", p_exp),
        ]:
            eng_p = eng_dir / f"{name}_{prec}.plan"
            sz, t = build_trt_engine(trt, onnx_p, eng_p, prec)
            build_info["engines"][prec][name] = {"mb": round(sz, 2), "build_s": round(t, 2)}

    build_log.write_text(json.dumps(build_info, indent=2), encoding="utf-8")
    print(f"All 6 TensorRT 10.7 SmolVLA engines built! Summary -> {build_log}")


if __name__ == "__main__":
    main()
