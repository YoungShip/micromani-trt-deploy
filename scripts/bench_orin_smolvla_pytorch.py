"""Jetson AGX Orin native PyTorch Eager baseline for SmolVLA (B-rel, 403M).

Runs the unmodified LeRobot SmolVLAPolicy eager inference on the held-out val10
frames (same evaluation pack as RTX 3090 Phase 0 and Orin TensorRT Phase 2):
  1. Production baseline (with smolvla_fp32 hook: VLM BF16 + Action Expert FP32,
     matching the exact RTX 3090 Phase 0 511.07 ms baseline)
  2. Native BF16 eager (VLM BF16 + Action Expert BF16, confirming eager remains
     ARM CPU launch-bound on Jetson even without the FP32 expert guard)
Verifies numerical parity against phase0_ref_outputs.npz and captures tegrastats
GPU/CPU/power telemetry.
"""
import argparse
import gc
import importlib.machinery
import json
import math
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _install_minimal_stubs():
    """Stub unused media packages so LeRobot SmolVLA runs without torchvision/av on Jetson."""
    class _StubMod(types.ModuleType):
        def __getattr__(self, k):
            if k.startswith("__"):
                raise AttributeError(k)
            return type(k, (), {})

    for name in [
        "torchvision", "torchvision.transforms", "torchvision.transforms.v2",
        "torchvision.transforms.v2.functional", "torchvision.transforms.functional",
        "torchvision.io", "torchvision.utils", "av", "av.logging", "cv2",
    ]:
        if name not in sys.modules:
            m = _StubMod(name)
            m.__spec__ = importlib.machinery.ModuleSpec(name, None)
            m.__path__ = []
            sys.modules[name] = m
    sys.modules["torchvision"].transforms = sys.modules["torchvision.transforms"]
    sys.modules["torchvision.transforms"].v2 = sys.modules["torchvision.transforms.v2"]
    sys.modules["torchvision.transforms"].functional = sys.modules["torchvision.transforms.functional"]
    sys.modules["torchvision"].io = sys.modules["torchvision.io"]
    sys.modules["av"].logging = sys.modules["av.logging"]
    sys.modules["av.logging"].WARNING = 24
    sys.modules["av.logging"].ERROR = 16


_install_minimal_stubs()

import numpy as np
import torch
import torch.nn as nn

from _env import DEFAULT_ARTIFACTS_DIR, DEFAULT_BENCHMARKS_DIR, stats_ms

DEFAULT_TASK = "Pick and place micro component"
MM = np.array([1e-3, 1e-3, 1e-3, 1.0], dtype=np.float64)


def inspect_dtypes(policy):
    groups = {
        "vision_model": policy.model.vlm_with_expert.get_vlm_model().vision_model,
        "connector": policy.model.vlm_with_expert.get_vlm_model().connector,
        "vlm_text_model": policy.model.vlm_with_expert.get_vlm_model().text_model,
        "lm_expert": policy.model.vlm_with_expert.lm_expert,
        "state_action_projs": nn.ModuleList([
            policy.model.state_proj,
            policy.model.action_in_proj,
            policy.model.action_out_proj,
            policy.model.action_time_mlp_in,
            policy.model.action_time_mlp_out,
        ]),
    }
    out = {}
    for k, mod in groups.items():
        dtypes = {}
        n = 0
        for p in mod.parameters():
            n += p.numel()
            dt = str(p.dtype).replace("torch.", "")
            dtypes[dt] = dtypes.get(dt, 0) + p.numel()
        out[k] = {"params_M": round(n / 1e6, 3), "dtypes": {dk: round(dv / 1e6, 3) for dk, dv in dtypes.items()}}
    return out


def _patch_offline_vlm_from_config():
    """Instantiate VLM architecture from local config & tokenizer (checkpoint already stores all 500 tensors)."""
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    def _from_config_bf16(model_id, *args, **kwargs):
        cfg = AutoConfig.from_pretrained(model_id, local_files_only=True)
        return AutoModelForImageTextToText.from_config(cfg).to(torch.bfloat16)

    AutoModelForImageTextToText.from_pretrained = classmethod(
        lambda cls, model_id, *a, **kw: _from_config_bf16(model_id, *a, **kw)
    )
    AutoProcessor.from_pretrained = classmethod(
        lambda cls, model_id, *a, **kw: types.SimpleNamespace(
            tokenizer=AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        )
    )


@torch.inference_mode()
def run_one_mode(
    mode_name: str,
    expert_fp32: bool,
    ckpt_brel: Path,
    val_data,
    ref_chunks,
    task: str,
    warmup: int,
    iters: int,
    use_tegrastats: bool,
):
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.policies.smolvla import smolvlm_with_expert as _swe
    from lerobot.policies.smolvla.modeling_smolvla import (
        OBS_LANGUAGE_ATTENTION_MASK,
        OBS_LANGUAGE_TOKENS,
        make_att_2d_masks,
        pad_tensor,
    )
    import smolvla_rel

    orig_init = _swe._ORIG_INIT
    if expert_fp32:
        def _init_fp32(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            self.lm_expert.float()
        _swe.SmolVLMWithExpertModel.__init__ = _init_fp32
    else:
        def _init_bf16(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            self.lm_expert.to(torch.bfloat16)
        _swe.SmolVLMWithExpertModel.__init__ = _init_bf16

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    policy = get_policy_class("smolvla").from_pretrained(str(ckpt_brel)).to("cuda").eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(ckpt_brel))
    torch.cuda.synchronize()
    load_sec = time.perf_counter() - t_load0

    dtype_summary = inspect_dtypes(policy)
    print(f"\n[{mode_name}] Loaded in {load_sec:.2f}s | dtypes={json.dumps(dtype_summary)}", flush=True)

    g_imgs = val_data["global_rgb"]
    w_imgs = val_data["wrist_right_rgb"]
    s4_arr = val_data["state4"]
    n_frames = len(g_imgs)

    def make_raw_batch(idx):
        return {
            "observation.images.camera1": torch.from_numpy(np.ascontiguousarray(g_imgs[idx])).permute(2, 0, 1).float() / 255.0,
            "observation.images.camera2": torch.from_numpy(np.ascontiguousarray(w_imgs[idx])).permute(2, 0, 1).float() / 255.0,
            "observation.state": torch.tensor(np.asarray(s4_arr[idx], np.float64) * MM, dtype=torch.float32),
            "task": task,
        }

    def run_official(idx):
        b = make_raw_batch(idx)
        torch.manual_seed(0)
        a = post(policy.predict_action_chunk(pre(b)))
        return a[0].float().cpu().numpy().astype(np.float64) / MM

    def run_decomposed(idx):
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(12)]
        torch.cuda.synchronize()
        t_start = time.perf_counter()

        b_raw = make_raw_batch(idx)
        batch = pre(b_raw)
        torch.manual_seed(0)
        torch.cuda.synchronize()
        t_s1 = time.perf_counter()

        ev[0].record()
        batch_p = policy._prepare_batch(batch)
        images, img_masks = policy.prepare_images(batch_p)
        state = policy.prepare_state(batch_p)
        lang_tokens = batch_p[OBS_LANGUAGE_TOKENS]
        lang_masks = batch_p[OBS_LANGUAGE_ATTENTION_MASK]
        mdl = policy.model
        bsize = state.shape[0]
        device = state.device
        noise = mdl.sample_noise((bsize, mdl.config.chunk_size, mdl.config.max_action_dim), device)
        ev[1].record()

        ev[2].record()
        img_embs, img_pad_masks, att_masks = [], [], []
        for img, img_mask in zip(images, img_masks, strict=False):
            ie = mdl.vlm_with_expert.embed_image(img)
            ie_dim = ie.shape[-1]
            ie = ie * torch.tensor(ie_dim**0.5, dtype=ie.dtype, device=ie.device)
            bsz, n_ie = ie.shape[:2]
            im_m = img_mask[:, None].expand(bsz, n_ie)
            img_embs.append(ie)
            img_pad_masks.append(im_m)
            att_masks += [0] * n_ie
        ev[3].record()

        ev[4].record()
        lang_emb = mdl.vlm_with_expert.embed_language_tokens(lang_tokens)
        lang_emb = lang_emb * math.sqrt(lang_emb.shape[-1])
        att_masks += [0] * lang_emb.shape[1]
        state_emb = mdl.state_proj(state)
        state_emb = state_emb[:, None, :] if state_emb.ndim == 2 else state_emb
        state_mask = torch.ones(state_emb.shape[0], state_emb.shape[1], dtype=torch.bool, device=state_emb.device)
        att_masks += [1] * state_emb.shape[1]
        prefix_embs = torch.cat([*img_embs, lang_emb, state_emb], dim=1)
        prefix_pad_masks = torch.cat([*img_pad_masks, lang_masks, state_mask], dim=1)
        prefix_att_masks = torch.tensor(att_masks, dtype=torch.bool, device=prefix_pad_masks.device)[None, :]
        if prefix_pad_masks.shape[1] < mdl.prefix_length:
            prefix_embs = pad_tensor(prefix_embs, mdl.prefix_length, pad_value=0)
            prefix_pad_masks = pad_tensor(prefix_pad_masks, mdl.prefix_length, pad_value=0)
            prefix_att_masks = pad_tensor(prefix_att_masks, mdl.prefix_length, pad_value=0)
        prefix_att_masks = prefix_att_masks.expand(bsize, -1)
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        ev[5].record()

        ev[6].record()
        _, past_key_values = mdl.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=mdl.config.use_cache,
            fill_kv_cache=True,
        )
        ev[7].record()

        ev[8].record()
        num_steps = mdl.config.num_steps
        dt = -1.0 / num_steps
        x_t = noise
        for step in range(num_steps):
            t_val = 1.0 + step * dt
            t_tensor = torch.tensor(t_val, dtype=torch.float32, device=device).expand(bsize)
            v_t = mdl.denoise_step(
                x_t=x_t,
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                timestep=t_tensor,
            )
            x_t = x_t + dt * v_t
        ev[9].record()

        ev[10].record()
        orig_adim = policy.config.action_feature.shape[0]
        actions = x_t[:, :, :orig_adim]
        actions = smolvla_rel.rel_to_abs(actions, batch_p)
        a_post = post(actions)
        ev[11].record()
        out_np = a_post[0].float().cpu().numpy().astype(np.float64) / MM
        torch.cuda.synchronize()
        t_end = time.perf_counter()

        s1 = (t_s1 - t_start) * 1000.0
        s2 = ev[0].elapsed_time(ev[1])
        s3 = ev[2].elapsed_time(ev[3])
        s4 = ev[4].elapsed_time(ev[5])
        s5 = ev[6].elapsed_time(ev[7])
        s6 = ev[8].elapsed_time(ev[9])
        e2e = (t_end - t_start) * 1000.0
        return out_np, {
            "s1_cpu_pre_h2d": s1,
            "s2_prepare_imgs_state": s2,
            "s3_siglip_vision": s3,
            "s4_lang_state_prefix_asm": s4,
            "s5_vlm_prefix_prefill": s5,
            "s6_denoise_10steps": s6,
            "s7_rel_post_d2h": e2e - (s1 + s2 + s3 + s4 + s5 + s6),
            "e2e_ms": e2e,
        }

    ref0 = run_official(0)
    dec0, _ = run_decomposed(0)
    dec_diff = float(np.max(np.abs(ref0 - dec0)))
    print(f"[{mode_name}] Decomposed vs Official max abs diff (mm): {dec_diff:.9f}", flush=True)
    assert dec_diff < 1e-5, f"Decomposed mismatch: {dec_diff}"

    for w in range(warmup):
        run_decomposed(w % n_frames)

    tegra_proc = None
    tegra_lines = []
    if use_tegrastats:
        tegra_proc = subprocess.Popen(
            ["tegrastats", "--interval", "1000"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )

    all_t = {k: [] for k in [
        "s1_cpu_pre_h2d", "s2_prepare_imgs_state", "s3_siglip_vision",
        "s4_lang_state_prefix_asm", "s5_vlm_prefix_prefill",
        "s6_denoise_10steps", "s7_rel_post_d2h", "e2e_ms",
    ]}
    preds = np.zeros((iters, 50, 4), dtype=np.float64)
    for i in range(iters):
        out_np, tm = run_decomposed(i % n_frames)
        preds[i] = out_np
        for k, v in tm.items():
            all_t[k].append(v)

    if tegra_proc is not None:
        tegra_proc.terminate()
        try:
            out_t, _ = tegra_proc.communicate(timeout=3)
            tegra_lines = [ln.strip() for ln in out_t.splitlines() if ln.strip()][:8]
        except Exception:
            tegra_proc.kill()

    diff_mm = np.abs(preds - ref_chunks[:iters]) * MM[None, None, :]
    xyz_mean = float(diff_mm[:, :, :3].mean())
    xyz_p99 = float(np.percentile(diff_mm[:, :, :3], 99))
    xyz_max = float(diff_mm[:, :, :3].max())
    e2e_s = stats_ms(all_t["e2e_ms"])
    fps = round(1000.0 / e2e_s["p50"], 2)

    print(
        f"[{mode_name}] E2E P50={e2e_s['p50']:.2f}ms P99={e2e_s['p99']:.2f}ms ({fps:.2f} Hz) | "
        f"xyz mean vs 3090 ref={xyz_mean:.5f}mm max={xyz_max:.4f}mm",
        flush=True,
    )
    res = {
        "name": mode_name,
        "expert_fp32": expert_fp32,
        "load_time_s": round(load_sec, 2),
        "decomposed_vs_official_max_abs_diff": dec_diff,
        "dtype_summary": dtype_summary,
        "parity_vs_3090_phase0_ref": {
            "frames": iters,
            "xyz_mean_abs_err_mm": round(xyz_mean, 6),
            "xyz_p99_abs_err_mm": round(xyz_p99, 6),
            "xyz_max_abs_err_mm": round(xyz_max, 6),
        },
        "peak_cuda_alloc_MB": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
        "peak_cuda_reserved_MB": round(torch.cuda.max_memory_reserved() / 1024**2, 2),
        "stages_ms": {k: stats_ms(v) for k, v in all_t.items()},
        "fps_p50": fps,
        "tegrastats_samples": tegra_lines,
    }
    del policy, pre, post
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser(description="Benchmark native PyTorch eager SmolVLA baseline on Jetson AGX Orin.")
    ap.add_argument("--ckpt-brel", type=Path, required=True)
    ap.add_argument("--code-dir", type=Path, required=True)
    ap.add_argument("--rel-stats", type=Path, required=True)
    ap.add_argument("--hf-hub", type=Path, required=True)
    ap.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    ap.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--no-tegrastats", action="store_true")
    args = ap.parse_args()

    os.environ["HF_HUB_CACHE"] = str(args.hf_hub)
    os.environ["MM_REL_STATS"] = str(args.rel_stats)
    sys.path.insert(0, str(args.code_dir))

    _patch_offline_vlm_from_config()

    from lerobot.policies.smolvla import smolvlm_with_expert as _swe
    _swe._ORIG_INIT = _swe.SmolVLMWithExpertModel.__init__

    val_data = np.load(args.artifacts_dir / "val10_frames.npz")
    ref = np.load(args.artifacts_dir / "phase0_ref_outputs.npz")
    ref_chunks = ref["brel_val10_chunks"]
    has_tegra = (not args.no_tegrastats) and (shutil.which("tegrastats") is not None)

    print(
        f"=== Orin SmolVLA PyTorch Baseline | GPU: {torch.cuda.get_device_name(0)} | "
        f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} ===",
        flush=True,
    )

    r_prod = run_one_mode(
        "O0_orin_pytorch_eager_prod_fp32expert", True, args.ckpt_brel, val_data, ref_chunks,
        DEFAULT_TASK, args.warmup, args.iters, has_tegra,
    )
    r_bf16 = run_one_mode(
        "O0b_orin_pytorch_eager_bf16", False, args.ckpt_brel, val_data, ref_chunks,
        DEFAULT_TASK, args.warmup, args.iters, has_tegra,
    )

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "warmup": args.warmup,
        "iters": args.iters,
        "results": [r_prod, r_bf16],
    }
    out_p = args.benchmarks_dir / "orin_phase0_smolvla_pytorch.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
