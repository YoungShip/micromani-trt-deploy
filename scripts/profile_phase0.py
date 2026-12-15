"""Phase 0 Baseline Profiling for MicroMani PLR-v4 (B-rel SmolVLA + E + C) on RTX 3090.

Measures end-to-end latency, per-stage CUDA Event breakdowns, peak VRAM, and NVTX
annotations for Nsight Systems profiling. Saves reference outputs on held-out val10
frames to verify numerical equivalence of all downstream TensorRT/CUDA optimizations.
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
import torchvision.models as tvm

from _env import DEFAULT_ARTIFACTS_DIR, DEFAULT_BENCHMARKS_DIR, attach_policy_code_dir, stats_ms

ROI = (252, 204, 256, 192)  # (x0, y0, w, h)
IMNET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEFAULT_TASK = "Pick and place micro component"
MM = np.array([1e-3, 1e-3, 1e-3, 1.0], dtype=np.float64)


def preprocess_roi_prod(img_rgb: np.ndarray, mean_t: torch.Tensor, std_t: torch.Tensor) -> torch.Tensor:
    x0, y0, w, h = ROI
    crop = np.ascontiguousarray(img_rgb[y0 : y0 + h, x0 : x0 + w])
    x = torch.from_numpy(crop).to("cuda").permute(2, 0, 1).float() / 255.0
    return ((x - mean_t) / std_t)[None]


class EyeNet(nn.Module):
    """Local visual alignment head (E): ResNet-18 backbone + 2D state (z, gripper) -> (dx, dy) mm."""

    def __init__(self):
        super().__init__()
        self.bb = tvm.resnet18(weights=None)
        self.bb.fc = nn.Identity()
        self.head = nn.Sequential(nn.Linear(514, 256), nn.ReLU(), nn.Linear(256, 2))

    def forward(self, img, st):
        return self.head(torch.cat([self.bb(img), st], 1))


def load_eye(ckpt_e: Path, device="cuda"):
    ck = torch.load(ckpt_e, map_location="cpu", weights_only=False)
    net = EyeNet().to(device).eval()
    net.load_state_dict(ck["state_dict"], strict=True)
    mu = np.asarray(ck["smu"][2:], dtype=np.float32)
    sd = np.asarray(ck["ssd"][2:], dtype=np.float32)
    return net, mu, sd


def load_confirm(ckpt_c: Path, device="cuda"):
    sd = torch.load(ckpt_c, map_location="cpu", weights_only=False)
    net = tvm.resnet18(weights=None)
    net.fc = nn.Linear(512, 1)
    net.load_state_dict(sd, strict=True)
    net = net.to(device).eval()
    meta_path = ckpt_c.with_suffix(".json")
    thr = 0.5
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        thr = float(meta.get("thr", meta.get("threshold", 0.5)))
    return net, thr


@torch.inference_mode()
def profile_eye_and_confirm(val_data, ckpt_e: Path, ckpt_c: Path, plr_check: Path, nsys_mode=False):
    chk = np.load(plr_check)
    wrist = val_data["wrist_right_rgb"]
    state14 = val_data["state14"]
    n_frames = len(wrist)
    mean_t = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
    std_t = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]

    # --- Model E ---
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    net_e, mu_e, sd_e = load_eye(ckpt_e, "cuda")

    e_errs = []
    for crop, sz, sg, ex, ey in zip(chk["eye_crops"], chk["eye_sz"], chk["eye_sg"], chk["eye_ex"], chk["eye_ey"]):
        hwc = np.transpose(crop, (1, 2, 0)) if crop.shape[0] == 3 else crop
        x = (hwc.astype(np.float32) / 255.0 - IMNET_MEAN) / IMNET_STD
        im_t = torch.from_numpy(x.transpose(2, 0, 1)[None].copy()).cuda()
        st_t = torch.tensor([[(sz - mu_e[0]) / sd_e[0], (sg - mu_e[1]) / sd_e[1]]], dtype=torch.float32, device="cuda")
        out = net_e(im_t, st_t)[0].cpu().numpy()
        e_errs.append(max(abs(float(out[0]) - float(ex)), abs(float(out[1]) - float(ey))))
    e_check_max_err = float(max(e_errs))
    assert e_check_max_err < 1e-3, f"E check failed: {e_check_max_err}"

    e_ref_val10 = np.zeros((n_frames, 2), dtype=np.float32)
    for i in range(n_frames):
        im_t = preprocess_roi_prod(wrist[i], mean_t, std_t)
        raw_st = np.array([state14[i, 9] * 1e-3, state14[i, 13]], dtype=np.float32)
        st_t = torch.from_numpy(((raw_st - mu_e) / sd_e)[None]).cuda()
        e_ref_val10[i] = net_e(im_t, st_t)[0].cpu().numpy()

    warmup, iters = (10, 20) if nsys_mode else (30, 200)
    pre_ms, gpu_ms, e2e_ms = [], [], []
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for it in range(warmup + iters):
        idx = it % n_frames
        img = wrist[idx]
        raw_st = np.array([state14[idx, 9] * 1e-3, state14[idx, 13]], dtype=np.float32)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if nsys_mode and it >= warmup:
            torch.cuda.nvtx.range_push("E_total")
            torch.cuda.nvtx.range_push("E_preprocess_cpu_h2d")
        im_t = preprocess_roi_prod(img, mean_t, std_t)
        st_t = torch.from_numpy(((raw_st - mu_e) / sd_e)[None]).cuda()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        if nsys_mode and it >= warmup:
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_push("E_forward_gpu")
        ev0.record()
        out = net_e(im_t, st_t)
        ev1.record()
        _ = out.cpu().numpy()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        if nsys_mode and it >= warmup:
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_pop()
        if it >= warmup:
            pre_ms.append((t1 - t0) * 1000.0)
            gpu_ms.append(ev0.elapsed_time(ev1))
            e2e_ms.append((t2 - t0) * 1000.0)

    res_e = {
        "plr_check_max_abs_err_mm": round(e_check_max_err, 6),
        "params_M": round(sum(p.numel() for p in net_e.parameters()) / 1e6, 3),
        "peak_vram_alloc_MB": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
        "peak_vram_reserved_MB": round(torch.cuda.max_memory_reserved() / 1024**2, 2),
        "preprocess_h2d_ms": stats_ms(pre_ms),
        "gpu_forward_ms": stats_ms(gpu_ms),
        "e2e_ms": stats_ms(e2e_ms),
    }
    del net_e

    # --- Model C ---
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    net_c, thr_c = load_confirm(ckpt_c, "cuda")

    c_errs = []
    for crop, ref_p in zip(chk["c_crops"], chk["c_p"]):
        hwc = np.transpose(crop, (1, 2, 0)) if crop.shape[0] == 3 else crop
        x = (hwc.astype(np.float32) / 255.0 - IMNET_MEAN) / IMNET_STD
        im_t = torch.from_numpy(x.transpose(2, 0, 1)[None].copy()).cuda()
        p = float(torch.sigmoid(net_c(im_t)).item())
        c_errs.append(abs(p - float(ref_p)))
    c_check_max_err = float(max(c_errs))
    assert c_check_max_err < 1e-3, f"C check failed: {c_check_max_err}"

    c_ref_val10 = np.zeros((n_frames,), dtype=np.float32)
    for i in range(n_frames):
        im_t = preprocess_roi_prod(wrist[i], mean_t, std_t)
        c_ref_val10[i] = float(torch.sigmoid(net_c(im_t)).item())

    pre_ms, gpu_ms, e2e_ms = [], [], []
    for it in range(warmup + iters):
        idx = it % n_frames
        img = wrist[idx]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if nsys_mode and it >= warmup:
            torch.cuda.nvtx.range_push("C_total")
            torch.cuda.nvtx.range_push("C_preprocess_cpu_h2d")
        im_t = preprocess_roi_prod(img, mean_t, std_t)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        if nsys_mode and it >= warmup:
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_push("C_forward_gpu")
        ev0.record()
        p = torch.sigmoid(net_c(im_t))
        ev1.record()
        _ = float(p.item())
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        if nsys_mode and it >= warmup:
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_pop()
        if it >= warmup:
            pre_ms.append((t1 - t0) * 1000.0)
            gpu_ms.append(ev0.elapsed_time(ev1))
            e2e_ms.append((t2 - t0) * 1000.0)

    res_c = {
        "plr_check_max_abs_err_prob": round(c_check_max_err, 6),
        "threshold": thr_c,
        "params_M": round(sum(p.numel() for p in net_c.parameters()) / 1e6, 3),
        "peak_vram_alloc_MB": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
        "peak_vram_reserved_MB": round(torch.cuda.max_memory_reserved() / 1024**2, 2),
        "preprocess_h2d_ms": stats_ms(pre_ms),
        "gpu_forward_ms": stats_ms(gpu_ms),
        "e2e_ms": stats_ms(e2e_ms),
    }
    del net_c
    return res_e, res_c, e_ref_val10, c_ref_val10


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


@torch.inference_mode()
def profile_smolvla_brel(val_data, ckpt_brel: Path, task: str, nsys_mode=False):
    import smolvla_fp32  # noqa: F401  # optional project hook keeping expert weights in FP32
    import smolvla_rel
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import (
        OBS_LANGUAGE_ATTENTION_MASK,
        OBS_LANGUAGE_TOKENS,
        make_att_2d_masks,
        pad_tensor,
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    policy = get_policy_class("smolvla").from_pretrained(str(ckpt_brel)).to("cuda").eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(ckpt_brel))
    load_sec = time.perf_counter() - t_load0

    dtype_summary = inspect_dtypes(policy)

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

    shapes_info = {}

    def run_decomposed(idx, record_nvtx=False):
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(14)]
        torch.cuda.synchronize()
        t_start = time.perf_counter()

        if record_nvtx:
            torch.cuda.nvtx.range_push("Brel_total")
            torch.cuda.nvtx.range_push("S1_cpu_pre_h2d")
        b_raw = make_raw_batch(idx)
        batch = pre(b_raw)
        torch.manual_seed(0)
        torch.cuda.synchronize()
        t_s1 = time.perf_counter()
        if record_nvtx:
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_push("S2_prepare_imgs_state")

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
        if record_nvtx:
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_push("S3_siglip_vision")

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
        if record_nvtx:
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_push("S4_lang_state_prefix_asm")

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
        if record_nvtx:
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_push("S5_vlm_prefix_prefill")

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
        if record_nvtx:
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_push("S6_denoise_10steps")

        ev[8].record()
        num_steps = mdl.config.num_steps
        dt = -1.0 / num_steps
        x_t = noise
        for step in range(num_steps):
            if record_nvtx:
                torch.cuda.nvtx.range_push(f"denoise_step_{step}")
            t_val = 1.0 + step * dt
            t_tensor = torch.tensor(t_val, dtype=torch.float32, device=device).expand(bsize)
            v_t = mdl.denoise_step(
                x_t=x_t,
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                timestep=t_tensor,
            )
            x_t = x_t + dt * v_t
            if record_nvtx:
                torch.cuda.nvtx.range_pop()
        ev[9].record()
        if record_nvtx:
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_push("S7_rel_post_d2h")

        ev[10].record()
        orig_adim = policy.config.action_feature.shape[0]
        actions = x_t[:, :, :orig_adim]
        actions = smolvla_rel.rel_to_abs(actions, batch_p)
        a_post = post(actions)
        ev[11].record()
        out_np = a_post[0].float().cpu().numpy().astype(np.float64) / MM
        torch.cuda.synchronize()
        t_end = time.perf_counter()
        if record_nvtx:
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_pop()

        if not shapes_info:
            kv_sample = None
            if isinstance(past_key_values, dict):
                k0 = next(iter(past_key_values.keys()))
                v0 = past_key_values[k0]
                kv_sample = {
                    "type": "dict",
                    "num_layers": len(past_key_values),
                    "keys": list(past_key_values.keys())[:4],
                    "layer0_k": list(v0["key_states"].shape),
                    "layer0_v": list(v0["value_states"].shape),
                    "dtype": str(v0["key_states"].dtype),
                }
            shapes_info.update({
                "num_cameras": len(images),
                "img_shape": list(images[0].shape),
                "img_dtype": str(images[0].dtype),
                "img_emb_shape": list(img_embs[0].shape),
                "img_emb_dtype": str(img_embs[0].dtype),
                "lang_tokens_shape": list(lang_tokens.shape),
                "prefix_embs_shape": list(prefix_embs.shape),
                "prefix_embs_dtype": str(prefix_embs.dtype),
                "state_shape": list(state.shape),
                "noise_shape": list(noise.shape),
                "past_key_values": kv_sample,
                "out_chunk_shape": list(out_np.shape),
            })

        timings = {
            "s1_cpu_pre_h2d": (t_s1 - t_start) * 1000.0,
            "s2_prepare_imgs_state": ev[0].elapsed_time(ev[1]),
            "s3_siglip_vision": ev[2].elapsed_time(ev[3]),
            "s4_lang_state_prefix_asm": ev[4].elapsed_time(ev[5]),
            "s5_vlm_prefix_prefill": ev[6].elapsed_time(ev[7]),
            "s6_denoise_10steps": ev[8].elapsed_time(ev[9]),
            "s7_rel_post_d2h": (t_end - t_start) * 1000.0 - (
                (t_s1 - t_start) * 1000.0
                + ev[0].elapsed_time(ev[1])
                + ev[2].elapsed_time(ev[3])
                + ev[4].elapsed_time(ev[5])
                + ev[6].elapsed_time(ev[7])
                + ev[8].elapsed_time(ev[9])
            ),
            "e2e_ms": (t_end - t_start) * 1000.0,
        }
        return out_np, timings

    ref0 = run_official(0)
    dec0, _ = run_decomposed(0)
    max_diff = float(np.max(np.abs(ref0 - dec0)))
    print(f"[B-rel] Decomposed vs Official max abs diff (mm): {max_diff:.9f}")
    assert max_diff < 1e-6, f"Mismatch between decomposed and official: {max_diff}"

    warmup = 5 if nsys_mode else 10
    iters = 8 if nsys_mode else n_frames
    all_t = {k: [] for k in [
        "s1_cpu_pre_h2d", "s2_prepare_imgs_state", "s3_siglip_vision",
        "s4_lang_state_prefix_asm", "s5_vlm_prefix_prefill",
        "s6_denoise_10steps", "s7_rel_post_d2h", "e2e_ms",
    ]}
    brel_ref_chunks = np.zeros((n_frames, 50, 4), dtype=np.float64)

    for w in range(warmup):
        run_decomposed(w % n_frames, record_nvtx=False)

    for i in range(iters):
        out_np, tm = run_decomposed(i % n_frames, record_nvtx=nsys_mode)
        if not nsys_mode:
            brel_ref_chunks[i] = out_np
        for k, v in tm.items():
            all_t[k].append(v)

    res_brel = {
        "load_time_s": round(load_sec, 2),
        "decomposed_vs_official_max_abs_diff": max_diff,
        "dtype_summary": dtype_summary,
        "shapes": shapes_info,
        "peak_vram_alloc_MB": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
        "peak_vram_reserved_MB": round(torch.cuda.max_memory_reserved() / 1024**2, 2),
        "stages_ms": {k: stats_ms(v) for k, v in all_t.items()},
        "fps_p50": round(1000.0 / float(np.percentile(all_t["e2e_ms"], 50)), 2),
    }
    return res_brel, brel_ref_chunks


def main():
    ap = argparse.ArgumentParser(description="Phase 0 baseline profiling for SmolVLA + E + C.")
    ap.add_argument("--mode", choices=["bench", "nsys"], default="bench")
    ap.add_argument("--ckpt-brel", type=Path, required=True, help="Path to SmolVLA pretrained_model directory")
    ap.add_argument("--ckpt-e", type=Path, required=True, help="Path to alignment head E (.pt)")
    ap.add_argument("--ckpt-c", type=Path, required=True, help="Path to grasp confirmation head C (.pt)")
    ap.add_argument("--plr-check", type=Path, required=True, help="Path to plr_check.npz")
    ap.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    ap.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    ap.add_argument("--policy-code-dir", type=str, default=None, help="Directory with custom policy hooks")
    ap.add_argument("--task", type=str, default=DEFAULT_TASK)
    args = ap.parse_args()

    attach_policy_code_dir(args.policy_code_dir)
    nsys_mode = args.mode == "nsys"

    val_data = np.load(args.artifacts_dir / "val10_frames.npz")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} | PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | mode={args.mode}")

    res_e, res_c, e_ref, c_ref = profile_eye_and_confirm(
        val_data, args.ckpt_e, args.ckpt_c, args.plr_check, nsys_mode=nsys_mode
    )
    print(f"[E] check_err={res_e['plr_check_max_abs_err_mm']}mm | E2E P50={res_e['e2e_ms']['p50']}ms | VRAM={res_e['peak_vram_alloc_MB']}MB")
    print(f"[C] check_err={res_c['plr_check_max_abs_err_prob']} | E2E P50={res_c['e2e_ms']['p50']}ms | VRAM={res_c['peak_vram_alloc_MB']}MB")

    res_brel, brel_ref = profile_smolvla_brel(val_data, args.ckpt_brel, args.task, nsys_mode=nsys_mode)
    st = res_brel["stages_ms"]
    print(f"[B-rel] E2E P50={st['e2e_ms']['p50']}ms P99={st['e2e_ms']['p99']}ms ({res_brel['fps_p50']} Hz) | VRAM={res_brel['peak_vram_alloc_MB']}MB")
    for k in ["s1_cpu_pre_h2d", "s2_prepare_imgs_state", "s3_siglip_vision", "s4_lang_state_prefix_asm", "s5_vlm_prefix_prefill", "s6_denoise_10steps", "s7_rel_post_d2h"]:
        pct = 100.0 * st[k]["p50"] / st["e2e_ms"]["p50"]
        print(f"  {k:28s}: P50={st[k]['p50']:7.3f} ms ({pct:5.1f}%) | P99={st[k]['p99']:7.3f} ms")

    if not nsys_mode:
        out_json = args.benchmarks_dir / "phase0_baseline.json"
        out_ref = args.artifacts_dir / "phase0_ref_outputs.npz"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_ref.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "gpu": gpu_name,
            "pytorch": torch.__version__,
            "cuda": torch.version.cuda,
            "val10_frames": int(len(val_data["global_rgb"])),
            "E": res_e,
            "C": res_c,
            "B_rel": res_brel,
        }
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        np.savez(out_ref, e_val10=e_ref, c_val10=c_ref, brel_val10_chunks=brel_ref)
        print(f"Saved report -> {out_json}\nSaved reference outputs -> {out_ref}")


if __name__ == "__main__":
    main()
