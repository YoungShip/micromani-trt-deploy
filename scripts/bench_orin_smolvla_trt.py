"""Build & benchmark verified Hybrid TensorRT 10.x SmolVLA (403M) on Jetson AGX Orin.

Builds native SM 8.7 TensorRT engines from the exported static ONNX subgraphs:
  - siglip_b2_fp16.plan (FP16)
  - vlm_prefix_135_fp16_fp32norm.plan (FP16/BF16 + 418 FP32-pinned RMSNorm/Reduce/Pow layers)
  - action_expert_step_135_bf16.plan (BF16)
Then evaluates Stream (per-stage breakdown) and Full-Pipeline CUDA Graph latency,
50-frame val10 numerical parity against Phase 0 PyTorch reference outputs, and
optional tegrastats GPU utilization / thermal / power telemetry.
"""
import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from _env import DEFAULT_ARTIFACTS_DIR, DEFAULT_BENCHMARKS_DIR, register_cuda_and_trt_libs, stats_ms
from bench_smolvla_trt import MM
from bench_smolvla_trt_fp32norm import build_vlm_fp32norm
from bench_smolvla_trt_hybrid import HybridSmolVlaTrt
from export_smolvla_trt import build_trt_engine


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description="Build & benchmark Hybrid TensorRT 10.x SmolVLA on Jetson AGX Orin.")
    ap.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    ap.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    ap.add_argument("--trt-root", type=str, default=None)
    ap.add_argument("--rebuild", action="store_true", help="Force rebuild of all .plan engines")
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--no-tegrastats", action="store_true", help="Disable tegrastats power/thermal sampling")
    args = ap.parse_args()

    register_cuda_and_trt_libs(args.trt_root)
    import tensorrt as trt

    onnx_dir = args.artifacts_dir / "smolvla_onnx"
    eng_dir = args.artifacts_dir / "smolvla_engines_orin"
    eng_dir.mkdir(parents=True, exist_ok=True)
    const_path = args.artifacts_dir / "smolvla_constants.pt"
    val = np.load(args.artifacts_dir / "val10_frames.npz")
    ref = np.load(args.artifacts_dir / "phase0_ref_outputs.npz")
    g_imgs, w_imgs, s4_arr = val["global_rgb"], val["wrist_right_rgb"], val["state4"]
    ref_chunks = ref["brel_val10_chunks"]
    n_frames = len(g_imgs)

    print(f"=== Orin SmolVLA TRT {trt.__version__} | GPU: {torch.cuda.get_device_name(0)} ===", flush=True)

    build_times = {}
    sig_fp16 = eng_dir / "siglip_b2_fp16.plan"
    if args.rebuild or not sig_fp16.exists():
        print("Building siglip_b2_fp16.plan ...", flush=True)
        sz, dt = build_trt_engine(trt, onnx_dir / "siglip_b2.onnx", sig_fp16, "fp16")
        build_times["siglip_b2_fp16"] = {"size_mb": round(sz, 2), "build_s": round(dt, 2)}

    exp_bf16 = eng_dir / "action_expert_step_135_bf16.plan"
    if args.rebuild or not exp_bf16.exists():
        print("Building action_expert_step_135_bf16.plan ...", flush=True)
        sz, dt = build_trt_engine(trt, onnx_dir / "action_expert_step_135.onnx", exp_bf16, "bf16")
        build_times["action_expert_step_135_bf16"] = {"size_mb": round(sz, 2), "build_s": round(dt, 2)}

    print("Building vlm_prefix_135_fp16_fp32norm.plan ...", flush=True)
    t0 = time.perf_counter()
    vlm_fp32norm = build_vlm_fp32norm(trt, onnx_dir, eng_dir, rebuild=args.rebuild)
    build_times["vlm_prefix_135_fp16_fp32norm"] = {
        "size_mb": round(vlm_fp32norm.stat().st_size / 1024**2, 2),
        "build_s": round(time.perf_counter() - t0, 2),
    }

    has_tegrastats = (not args.no_tegrastats) and (shutil.which("tegrastats") is not None)
    configs = [
        ("O1_orin_hybrid_fp32norm_stream", vlm_fp32norm, False),
        ("O2_orin_hybrid_fp32norm_graph", vlm_fp32norm, True),
    ]
    results = []
    for name, vlm_p, use_graph in configs:
        print(f"Running {name} ...", flush=True)
        pipe = HybridSmolVlaTrt(trt, const_path, sig_fp16, vlm_p, exp_bf16, use_cuda_graph=use_graph)
        for w in range(args.warmup):
            pipe.infer_one(g_imgs[w % n_frames], w_imgs[w % n_frames], s4_arr[w % n_frames])

        tegra_proc = None
        tegra_lines = []
        if use_graph and has_tegrastats:
            tegra_proc = subprocess.Popen(
                ["tegrastats", "--interval", "500"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )

        preds = np.zeros_like(ref_chunks)
        tm_lists = {}
        for it in range(args.iters):
            idx = it % n_frames
            out_raw, tm = pipe.infer_one(g_imgs[idx], w_imgs[idx], s4_arr[idx])
            if it < n_frames:
                preds[idx] = out_raw
            for k, v in tm.items():
                tm_lists.setdefault(k, []).append(v)

        if tegra_proc is not None:
            tegra_proc.terminate()
            try:
                out_t, _ = tegra_proc.communicate(timeout=3)
                tegra_lines = [ln.strip() for ln in out_t.splitlines() if ln.strip()][:10]
            except Exception:
                tegra_proc.kill()

        diff_mm = np.abs(preds - ref_chunks) * MM[None, None, :]
        xyz_mean = float(diff_mm[:, :, :3].mean())
        xyz_p99 = float(np.percentile(diff_mm[:, :, :3], 99))
        xyz_max = float(diff_mm[:, :, :3].max())
        g_mean = float(diff_mm[:, :, 3].mean())
        g_max = float(diff_mm[:, :, 3].max())
        e2e_s = stats_ms(tm_lists["e2e_ms"])
        res = {
            "name": name,
            "gpu": torch.cuda.get_device_name(0),
            "siglip": sig_fp16.name,
            "vlm_prefix": vlm_p.name,
            "action_expert": exp_bf16.name,
            "cuda_graph": use_graph,
            "load_time_s": round(pipe.load_time_s, 3),
            "engine_disk_total_MB": round(pipe.engine_disk_mb, 2),
            "vram_delta_MB": pipe.vram_delta_mb,
            "accuracy_vs_phase0_val10_50frames": {
                "xyz_mean_abs_err_mm": round(xyz_mean, 6),
                "xyz_p99_abs_err_mm": round(xyz_p99, 6),
                "xyz_max_abs_err_mm": round(xyz_max, 6),
                "gripper_mean_abs_err_mm": round(g_mean, 6),
                "gripper_max_abs_err_mm": round(g_max, 6),
            },
            "stages_ms": {k: stats_ms(v) for k, v in tm_lists.items()},
            "fps_p50": round(1000.0 / e2e_s["p50"], 2),
            "tegrastats_samples": tegra_lines,
        }
        print(
            f"[{name:30s}] load={res['load_time_s']:.2f}s eng={res['engine_disk_total_MB']:.0f}MB | "
            f"E2E P50={e2e_s['p50']:6.2f}ms P99={e2e_s['p99']:6.2f}ms ({res['fps_p50']:5.1f} Hz) | "
            f"xyz mean={xyz_mean:.5f} p99={xyz_p99:.4f} max={xyz_max:.4f}mm",
            flush=True,
        )
        if not use_graph:
            for st_k in ("h2d_pre", "siglip_trt", "vlm_prefix_trt", "denoise_10steps_trt", "post_d2h"):
                if st_k in res["stages_ms"]:
                    print(f"    stage {st_k:20s}: P50={res['stages_ms'][st_k]['p50']:.2f}ms", flush=True)
        results.append(res)
        pipe.close()

    out_json = args.benchmarks_dir / "orin_phase2_trt_smolvla.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(0),
                "tensorrt": trt.__version__,
                "torch": torch.__version__,
                "build_times": build_times,
                "results": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
