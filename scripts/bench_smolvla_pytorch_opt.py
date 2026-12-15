"""Phase 2 (Part 1): Progressive SmolVLA (B-rel) PyTorch optimization & ablation on RTX 3090.

Ablates:
  - Exact static 512x512 SigLIP position_embedding (eliminating per-frame bucketize + masked scatter)
  - Zero-loss Prefix Padding-Token Compaction (177 -> 135 tokens, -23.7%)
  - Odd-layer cross-attention KV pre-projection (80 -> 8 projections/frame)
  - Dead layer-15 VLM FFN/o_proj pruning
  - Static RoPE cos/sin, static masks, cached prompt & timestep embeddings
  - PyTorch SDPA + BF16/FP16 Action Expert + Full End-to-End CUDA Graph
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

from _env import DEFAULT_ARTIFACTS_DIR, DEFAULT_BENCHMARKS_DIR, attach_policy_code_dir, stats_ms

DEFAULT_TASK = "Pick and place micro component"
MM = np.array([1e-3, 1e-3, 1e-3, 1.0], dtype=np.float64)


def make_rope_cos_sin(positions: torch.Tensor, head_dim: int, max_wavelength: float = 10_000.0):
    d_half = head_dim // 2
    freq_exp = (2.0 / head_dim) * torch.arange(d_half, dtype=torch.float32, device=positions.device)
    timescale = max_wavelength ** freq_exp
    radians = positions[..., None].to(torch.float32) / timescale[None, None, :]
    radians = radians[..., None, :]
    return torch.cos(radians), torch.sin(radians)


def apply_rope_cached(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    dtype = x.dtype
    x_f = x.to(torch.float32)
    d_half = x_f.shape[-1] // 2
    x1, x2 = x_f[..., :d_half], x_f[..., d_half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(dtype)


def sdpa_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_mask_bool: torch.Tensor) -> torch.Tensor:
    b, lq, hq, d = q.shape
    hkv = k.shape[2]
    groups = hq // hkv
    if groups > 1:
        k = k[:, :, :, None, :].expand(b, k.shape[1], hkv, groups, d).reshape(b, k.shape[1], hq, d)
        v = v[:, :, :, None, :].expand(b, v.shape[1], hkv, groups, d).reshape(b, v.shape[1], hq, d)
    qt = q.transpose(1, 2)
    kt = k.transpose(1, 2).to(qt.dtype)
    vt = v.transpose(1, 2).to(qt.dtype)
    out = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=attn_mask_bool[:, None, :, :])
    return out.transpose(1, 2).reshape(b, lq, hq * d)


def compute_exact_siglip_pos_ids(emb_mod, device) -> torch.Tensor:
    """Compute exact 512x512 (32x32=1024) position_ids once, matching SmolVLMVisionEmbeddings."""
    num_side = emb_mod.num_patches_per_side
    boundaries = torch.arange(1 / num_side, 1.0, 1 / num_side, device=device)
    h_idx = torch.arange(32, device=device, dtype=torch.float32)
    w_idx = torch.arange(32, device=device, dtype=torch.float32)
    frac_h = torch.clamp(h_idx[None, :] * (1.0 / 32.0), max=(1.0 - 1e-6)).to(emb_mod.patch_embedding.weight.dtype)
    frac_w = torch.clamp(w_idx[None, :] * (1.0 / 32.0), max=(1.0 - 1e-6)).to(emb_mod.patch_embedding.weight.dtype)
    bh = torch.bucketize(frac_h, boundaries, right=True)
    bw = torch.bucketize(frac_w, boundaries, right=True)
    return (bh[:, :, None] * num_side + bw[:, None, :]).reshape(1, -1)


class SiglipBatchedModule(nn.Module):
    """Static-graph batched 2-camera SigLIP + Connector + exact BF16 sqrt(960) scaling."""

    def __init__(self, vlm_model, out_dtype=torch.bfloat16):
        super().__init__()
        vm = vlm_model.vision_model
        self.patch_embedding = vm.embeddings.patch_embedding
        with torch.no_grad():
            pos_ids = compute_exact_siglip_pos_ids(vm.embeddings, vm.device)
            pe_exact = vm.embeddings.position_embedding(pos_ids).detach().clone()
        self.register_buffer("pos_emb_const", pe_exact)
        self.register_buffer("emb_scale", torch.tensor(math.sqrt(vlm_model.text_model.config.hidden_size), dtype=vm.dtype, device=vm.device))
        self.encoder_layers = vm.encoder.layers
        self.post_layernorm = vm.post_layernorm
        self.connector = vlm_model.connector
        self.out_dtype = out_dtype

    def forward(self, pixel_values_2cam: torch.Tensor) -> torch.Tensor:
        x = pixel_values_2cam.to(dtype=self.patch_embedding.weight.dtype)
        h = self.patch_embedding(x).flatten(2).transpose(1, 2) + self.pos_emb_const
        for layer in self.encoder_layers:
            out = layer(h, attention_mask=None)
            h = out[0] if isinstance(out, tuple) else out
        h = self.post_layernorm(h)
        h = self.connector(h)
        return (h * self.emb_scale).to(self.out_dtype)


class VlmPrefixModule(nn.Module):
    """16-layer compacted VLM prefix (135 valid tokens: 64 cam1 + 64 cam2 + 6 lang + 1 state)
    + odd-layer expert cross-attn KV pre-projection.
    """

    def __init__(self, policy, lang_emb_valid: torch.Tensor, prefix_mask_2d: torch.Tensor,
                 prefix_cos: torch.Tensor, prefix_sin: torch.Tensor, expert_dtype: torch.dtype):
        super().__init__()
        vwe = policy.model.vlm_with_expert
        self.vlm_layers = vwe.get_vlm_model().text_model.layers
        self.expert_layers = vwe.lm_expert.layers
        self.state_proj = policy.model.state_proj
        self.self_attn_every_n = vwe.self_attn_every_n_layers
        self.head_dim = vwe.vlm.config.text_config.head_dim
        self.num_layers = len(self.vlm_layers)
        self.expert_dtype = expert_dtype
        self.register_buffer("lang_emb_valid", lang_emb_valid)
        self.register_buffer("prefix_mask_2d", prefix_mask_2d)
        self.register_buffer("prefix_cos", prefix_cos)
        self.register_buffer("prefix_sin", prefix_sin)

    def forward(self, img_embs_2cam: torch.Tensor, state_pad: torch.Tensor):
        vlm_dtype = self.vlm_layers[0].self_attn.q_proj.weight.dtype
        cam1 = img_embs_2cam[0:1]
        cam2 = img_embs_2cam[1:2]
        st_e = self.state_proj(state_pad.to(self.state_proj.weight.dtype))[:, None, :]
        hidden = torch.cat([cam1, cam2, self.lang_emb_valid, st_e], dim=1)

        ks, vs = [], []
        for lidx in range(self.num_layers):
            layer = self.vlm_layers[lidx]
            h = layer.input_layernorm(hidden).to(vlm_dtype)
            in_shape = h.shape[:-1]
            h_shape = (*in_shape, -1, self.head_dim)
            q = layer.self_attn.q_proj(h).view(h_shape)
            k = layer.self_attn.k_proj(h).view(h_shape)
            v = layer.self_attn.v_proj(h).view(h_shape)
            q = apply_rope_cached(q, self.prefix_cos, self.prefix_sin)
            k = apply_rope_cached(k, self.prefix_cos, self.prefix_sin)

            if self.self_attn_every_n > 0 and (lidx % self.self_attn_every_n != 0):
                el = self.expert_layers[lidx]
                k_flat = k.to(self.expert_dtype).reshape(1, -1, k.shape[2] * k.shape[3])
                v_flat = v.to(self.expert_dtype).reshape(1, -1, v.shape[2] * v.shape[3])
                ek = el.self_attn.k_proj(k_flat).view(1, -1, k.shape[2], self.head_dim)
                ev = el.self_attn.v_proj(v_flat).view(1, -1, v.shape[2], self.head_dim)
                ks.append(ek.to(self.expert_dtype))
                vs.append(ev.to(self.expert_dtype))
            else:
                ks.append(k.to(self.expert_dtype))
                vs.append(v.to(self.expert_dtype))

            if lidx + 1 < self.num_layers:
                att_out = sdpa_gqa(q, k, v, self.prefix_mask_2d).to(vlm_dtype)
                out = layer.self_attn.o_proj(att_out) + hidden.to(vlm_dtype)
                res = out
                out = layer.mlp(layer.post_attention_layernorm(out).to(vlm_dtype)) + res
                hidden = out

        return torch.stack(ks, dim=0), torch.stack(vs, dim=0)


class ActionExpertStepModule(nn.Module):
    """Single Flow-Matching denoising step over compacted 135-token KV cache."""

    def __init__(self, policy, full_self_mask: torch.Tensor, cross_mask: torch.Tensor,
                 self_cos: torch.Tensor, self_sin: torch.Tensor,
                 cross_cos: torch.Tensor, cross_sin: torch.Tensor, expert_dtype: torch.dtype):
        super().__init__()
        vwe = policy.model.vlm_with_expert
        self.expert_layers = vwe.lm_expert.layers
        self.final_norm = vwe.lm_expert.norm
        self.action_in_proj = policy.model.action_in_proj
        self.action_time_mlp_in = policy.model.action_time_mlp_in
        self.action_time_mlp_out = policy.model.action_time_mlp_out
        self.action_out_proj = policy.model.action_out_proj
        self.self_attn_every_n = vwe.self_attn_every_n_layers
        self.head_dim = vwe.vlm.config.text_config.head_dim
        self.num_layers = len(self.expert_layers)
        self.expert_dtype = expert_dtype
        self.register_buffer("full_self_mask", full_self_mask)
        self.register_buffer("cross_mask", cross_mask)
        self.register_buffer("self_cos", self_cos)
        self.register_buffer("self_sin", self_sin)
        self.register_buffer("cross_cos", cross_cos)
        self.register_buffer("cross_sin", cross_sin)

    def forward(self, x_t: torch.Tensor, time_emb_50: torch.Tensor,
                kv_k: torch.Tensor, kv_v: torch.Tensor) -> torch.Tensor:
        a_emb = self.action_in_proj(x_t.to(self.expert_dtype))
        at = torch.cat([a_emb, time_emb_50.to(self.expert_dtype)], dim=2)
        hidden = self.action_time_mlp_out(F.silu(self.action_time_mlp_in(at)))

        for lidx in range(self.num_layers):
            el = self.expert_layers[lidx]
            h = el.input_layernorm(hidden).to(self.expert_dtype)
            h_shape = (1, 50, -1, self.head_dim)
            q = el.self_attn.q_proj(h).view(h_shape)

            if self.self_attn_every_n > 0 and (lidx % self.self_attn_every_n == 0):
                k = el.self_attn.k_proj(h).view(h_shape)
                v = el.self_attn.v_proj(h).view(h_shape)
                q = apply_rope_cached(q, self.self_cos, self.self_sin)
                k = apply_rope_cached(k, self.self_cos, self.self_sin)
                k_all = torch.cat([kv_k[lidx], k], dim=1)
                v_all = torch.cat([kv_v[lidx], v], dim=1)
                att_out = sdpa_gqa(q, k_all, v_all, self.full_self_mask).to(self.expert_dtype)
            else:
                q = apply_rope_cached(q, self.cross_cos, self.cross_sin)
                att_out = sdpa_gqa(q, kv_k[lidx], kv_v[lidx], self.cross_mask).to(self.expert_dtype)

            out = el.self_attn.o_proj(att_out) + hidden
            res = out
            out = el.mlp(el.post_attention_layernorm(out)) + res
            hidden = out

        hidden = self.final_norm(hidden)
        return self.action_out_proj(hidden).to(torch.float32)


def gpu_resize_with_pad_2cam(cam1_u8: torch.Tensor, cam2_u8: torch.Tensor) -> torch.Tensor:
    x = torch.stack([cam1_u8, cam2_u8], dim=0).permute(0, 3, 1, 2).to(torch.float32).mul_(1.0 / 255.0)
    resized = F.interpolate(x, size=(384, 512), mode="bilinear", align_corners=False)
    padded = F.pad(resized, (0, 0, 128, 0), value=0.0)
    return padded.mul_(2.0).sub_(1.0)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description="Progressive SmolVLA PyTorch optimization & CUDA Graph ablation.")
    ap.add_argument("--ckpt-brel", type=Path, required=True)
    ap.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    ap.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    ap.add_argument("--policy-code-dir", type=str, default=None)
    ap.add_argument("--task", type=str, default=DEFAULT_TASK)
    args = ap.parse_args()

    attach_policy_code_dir(args.policy_code_dir)
    import smolvla_fp32  # noqa: F401
    import smolvla_rel
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import (
        OBS_LANGUAGE_ATTENTION_MASK,
        OBS_LANGUAGE_TOKENS,
        create_sinusoidal_pos_embedding,
        make_att_2d_masks,
    )

    val = np.load(args.artifacts_dir / "val10_frames.npz")
    ref = np.load(args.artifacts_dir / "phase0_ref_outputs.npz")
    g_imgs, w_imgs, s4_arr = val["global_rgb"], val["wrist_right_rgb"], val["state4"]
    ref_chunks = ref["brel_val10_chunks"]
    n_frames = len(g_imgs)
    dev = torch.device("cuda")

    policy = get_policy_class("smolvla").from_pretrained(str(args.ckpt_brel)).to(dev).eval()
    pre, _ = make_pre_post_processors(policy.config, pretrained_path=str(args.ckpt_brel))

    b0 = pre({
        "observation.images.camera1": torch.from_numpy(np.ascontiguousarray(g_imgs[0])).permute(2, 0, 1).float() / 255.0,
        "observation.images.camera2": torch.from_numpy(np.ascontiguousarray(w_imgs[0])).permute(2, 0, 1).float() / 255.0,
        "observation.state": torch.tensor(np.asarray(s4_arr[0], np.float64) * MM, dtype=torch.float32),
        "task": args.task,
    })
    b0_p = policy._prepare_batch(b0)
    lang_tokens = b0_p[OBS_LANGUAGE_TOKENS]
    lang_masks = b0_p[OBS_LANGUAGE_ATTENTION_MASK]
    n_valid_lang = int(lang_masks.sum().item())
    lang_emb_full = policy.model.vlm_with_expert.embed_language_tokens(lang_tokens)
    lang_emb_valid = (lang_emb_full[:, :n_valid_lang, :] * math.sqrt(lang_emb_full.shape[-1])).contiguous()
    prefix_len = 64 + 64 + n_valid_lang + 1
    print(f"Compacted prefix length: 177 -> {prefix_len} (-{100*(177-prefix_len)/177:.1f}%, valid lang tokens={n_valid_lang})")

    prefix_pad_masks = torch.ones(1, prefix_len, dtype=torch.bool, device=dev)
    prefix_att_masks = torch.tensor([0] * (prefix_len - 1) + [1], dtype=torch.bool, device=dev)[None, :]
    prefix_mask_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_pos = torch.arange(prefix_len, dtype=torch.long, device=dev)[None, :]
    head_dim = policy.model.vlm_with_expert.vlm.config.text_config.head_dim
    prefix_cos, prefix_sin = make_rope_cos_sin(prefix_pos, head_dim)

    suffix_pad_masks = torch.ones(1, 50, dtype=torch.bool, device=dev)
    suffix_att_masks = torch.ones(1, 50, dtype=torch.bool, device=dev)
    prefix_pad_2d = torch.ones(1, 50, prefix_len, dtype=torch.bool, device=dev)
    suffix_att_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
    full_self_mask = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2).contiguous()
    cross_mask = torch.ones(1, 50, prefix_len, dtype=torch.bool, device=dev)

    self_pos = prefix_len + torch.arange(50, dtype=torch.long, device=dev)[None, :]
    cross_pos = torch.arange(50, dtype=torch.long, device=dev)[None, :]
    self_cos, self_sin = make_rope_cos_sin(self_pos, head_dim)
    cross_cos, cross_sin = make_rope_cos_sin(cross_pos, head_dim)

    num_steps = policy.model.config.num_steps
    dt = -1.0 / num_steps
    exp_h = policy.model.vlm_with_expert.expert_hidden_size
    time_embs = []
    for step in range(num_steps):
        t_tensor = torch.tensor([1.0 + step * dt], dtype=torch.float32, device=dev)
        te = create_sinusoidal_pos_embedding(
            t_tensor, exp_h, policy.model.config.min_period, policy.model.config.max_period, device=dev
        )
        time_embs.append(te[:, None, :].expand(1, 50, exp_h).contiguous())
    time_embs = torch.stack(time_embs, dim=0)

    torch.manual_seed(0)
    fixed_noise = policy.model.sample_noise((1, 50, 32), dev)

    rel_stats = smolvla_rel._S
    eps = 1e-8
    st_mean = torch.tensor(rel_stats["state_mean"], dtype=torch.float32, device=dev)
    st_std = torch.tensor(rel_stats["state_std"], dtype=torch.float32, device=dev) + eps
    act_mean = torch.tensor(rel_stats["action_mean"], dtype=torch.float32, device=dev)
    act_std = torch.tensor(rel_stats["action_std"], dtype=torch.float32, device=dev) + eps
    d_mean = torch.tensor(rel_stats["delta_mean"], dtype=torch.float32, device=dev)
    d_std = torch.tensor(rel_stats["delta_std"], dtype=torch.float32, device=dev) + eps

    expert_mods = [
        policy.model.vlm_with_expert.lm_expert,
        policy.model.state_proj,
        policy.model.action_in_proj,
        policy.model.action_time_mlp_in,
        policy.model.action_time_mlp_out,
        policy.model.action_out_proj,
    ]
    pristine_fp32_sds = [{k: v.detach().cpu().clone() for k, v in m.state_dict().items()} for m in expert_mods]

    def eval_variant(name: str, expert_dtype: torch.dtype, use_cuda_graph: bool):
        for m, sd in zip(expert_mods, pristine_fp32_sds):
            m.to(torch.float32)
            m.load_state_dict(sd)
            m.to(device=dev, dtype=expert_dtype)

        siglip = SiglipBatchedModule(policy.model.vlm_with_expert.get_vlm_model(), out_dtype=torch.bfloat16).eval()
        vlm_pref = VlmPrefixModule(policy, lang_emb_valid, prefix_mask_2d, prefix_cos, prefix_sin, expert_dtype).eval()
        expert_step = ActionExpertStepModule(
            policy, full_self_mask, cross_mask, self_cos, self_sin, cross_cos, cross_sin, expert_dtype
        ).eval()

        h_g = torch.empty((480, 640, 3), dtype=torch.uint8, pin_memory=True)
        h_w = torch.empty((480, 640, 3), dtype=torch.uint8, pin_memory=True)
        h_s4 = torch.empty((4,), dtype=torch.float32, pin_memory=True)
        h_out = torch.empty((50, 4), dtype=torch.float32, pin_memory=True)

        d_g = torch.empty((480, 640, 3), dtype=torch.uint8, device=dev)
        d_w = torch.empty((480, 640, 3), dtype=torch.uint8, device=dev)
        d_s4_mm = torch.empty((4,), dtype=torch.float32, device=dev)
        d_out_mm = torch.empty((50, 4), dtype=torch.float32, device=dev)

        def run_gpu_body():
            pix2 = gpu_resize_with_pad_2cam(d_g, d_w)
            img_embs = siglip(pix2)
            s_norm = (d_s4_mm - st_mean) / st_std
            s_pad = F.pad(s_norm[None, :], (0, 28), value=0.0)
            kv_k, kv_v = vlm_pref(img_embs, s_pad)
            x_t = fixed_noise
            for step in range(num_steps):
                v_t = expert_step(x_t, time_embs[step], kv_k, kv_v)
                x_t = x_t + dt * v_t
            a_xyz = x_t[0, :, :3] * d_std + d_mean + d_s4_mm[:3]
            a_g = x_t[0, :, 3:4] * act_std[3:4] + act_mean[3:4]
            d_out_mm.copy_(torch.cat([a_xyz, a_g], dim=-1))

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        stream = torch.cuda.Stream()
        graph = None
        if use_cuda_graph:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    d_g.copy_(h_g, non_blocking=True)
                    d_w.copy_(h_w, non_blocking=True)
                    d_s4_mm.copy_(h_s4, non_blocking=True)
                    run_gpu_body()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                run_gpu_body()
            stream.synchronize()

        def infer_one(idx: int):
            h_g.copy_(torch.from_numpy(g_imgs[idx]))
            h_w.copy_(torch.from_numpy(w_imgs[idx]))
            h_s4.copy_(torch.from_numpy((s4_arr[idx].astype(np.float64) * MM).astype(np.float32)))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if use_cuda_graph:
                with torch.cuda.stream(stream):
                    d_g.copy_(h_g, non_blocking=True)
                    d_w.copy_(h_w, non_blocking=True)
                    d_s4_mm.copy_(h_s4, non_blocking=True)
                    graph.replay()
                    h_out.copy_(d_out_mm, non_blocking=True)
                stream.synchronize()
                t1 = time.perf_counter()
                return h_out.numpy().astype(np.float64) / MM, {"e2e_ms": (t1 - t0) * 1000.0}
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
            with torch.cuda.stream(stream):
                ev[0].record(stream)
                d_g.copy_(h_g, non_blocking=True)
                d_w.copy_(h_w, non_blocking=True)
                d_s4_mm.copy_(h_s4, non_blocking=True)
                pix2 = gpu_resize_with_pad_2cam(d_g, d_w)
                ev[1].record(stream)
                img_embs = siglip(pix2)
                ev[2].record(stream)
                s_norm = (d_s4_mm - st_mean) / st_std
                s_pad = F.pad(s_norm[None, :], (0, 28), value=0.0)
                kv_k, kv_v = vlm_pref(img_embs, s_pad)
                ev[3].record(stream)
                x_t = fixed_noise
                for step in range(num_steps):
                    v_t = expert_step(x_t, time_embs[step], kv_k, kv_v)
                    x_t = x_t + dt * v_t
                ev[4].record(stream)
                a_xyz = x_t[0, :, :3] * d_std + d_mean + d_s4_mm[:3]
                a_g = x_t[0, :, 3:4] * act_std[3:4] + act_mean[3:4]
                d_out_mm.copy_(torch.cat([a_xyz, a_g], dim=-1))
                h_out.copy_(d_out_mm, non_blocking=True)
                ev[5].record(stream)
            stream.synchronize()
            t1 = time.perf_counter()
            return h_out.numpy().astype(np.float64) / MM, {
                "h2d_pre": ev[0].elapsed_time(ev[1]),
                "siglip_b2": ev[1].elapsed_time(ev[2]),
                "vlm_prefix": ev[2].elapsed_time(ev[3]),
                "denoise_10steps": ev[3].elapsed_time(ev[4]),
                "post_d2h": ev[4].elapsed_time(ev[5]),
                "e2e_ms": (t1 - t0) * 1000.0,
            }

        for w in range(15):
            infer_one(w % n_frames)

        preds = np.zeros_like(ref_chunks)
        tm_lists = {}
        for i in range(n_frames):
            out_raw, tm = infer_one(i)
            preds[i] = out_raw
            for k, v in tm.items():
                tm_lists.setdefault(k, []).append(v)

        diff_mm = np.abs(preds - ref_chunks) * MM[None, None, :]
        xyz_max_mm = float(diff_mm[:, :, :3].max())
        xyz_mean_mm = float(diff_mm[:, :, :3].mean())
        xyz_p99_mm = float(np.percentile(diff_mm[:, :, :3], 99))
        g_max_mm = float(diff_mm[:, :, 3].max())
        g_mean_mm = float(diff_mm[:, :, 3].mean())

        e2e_s = stats_ms(tm_lists["e2e_ms"])
        res = {
            "name": name,
            "expert_dtype": str(expert_dtype).replace("torch.", ""),
            "cuda_graph": use_cuda_graph,
            "prefix_len": prefix_len,
            "peak_vram_alloc_MB": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
            "peak_vram_reserved_MB": round(torch.cuda.max_memory_reserved() / 1024**2, 2),
            "accuracy_vs_phase0_val10_50frames": {
                "xyz_mean_abs_err_mm": round(xyz_mean_mm, 6),
                "xyz_p99_abs_err_mm": round(xyz_p99_mm, 6),
                "xyz_max_abs_err_mm": round(xyz_max_mm, 6),
                "gripper_mean_abs_err_mm": round(g_mean_mm, 6),
                "gripper_max_abs_err_mm": round(g_max_mm, 6),
            },
            "stages_ms": {k: stats_ms(v) for k, v in tm_lists.items()},
            "fps_p50": round(1000.0 / e2e_s["p50"], 2),
        }
        print(
            f"[{name:24s}] E2E P50={e2e_s['p50']:6.2f}ms P99={e2e_s['p99']:6.2f}ms ({res['fps_p50']:5.1f} Hz) "
            f"| VRAM={res['peak_vram_alloc_MB']:6.1f}MB | xyz mean={xyz_mean_mm:.5f} max={xyz_max_mm:.4f}mm"
        )
        return res

    results = [
        eval_variant("A1_opt_fp32_eager", torch.float32, False),
        eval_variant("A2_opt_bf16_eager", torch.bfloat16, False),
        eval_variant("A3_opt_bf16_cudagraph", torch.bfloat16, True),
        eval_variant("A4_opt_fp16_cudagraph", torch.float16, True),
    ]
    out_json = args.benchmarks_dir / "phase2_pytorch_opt.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
