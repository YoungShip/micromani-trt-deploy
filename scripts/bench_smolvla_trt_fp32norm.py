"""Phase 2 (Part 4): Verified Hybrid TensorRT 10.7 SmolVLA with FP32-Pinned RMSNorm.

Fixes FP16 overflow inside LlamaRMSNorm (Pow/ReduceMean when image embeddings scaled
by sqrt(960)=31.0 square past FP16 max 65,504) by pinning 418 / 3,868 RMSNorm/Reduce/
Pow/Sqrt layers in vlm_prefix_135 to FP32 via TensorRT 10.7 OBEY_PRECISION_CONSTRAINTS
while keeping all MatMul/GEMM/Attention layers in FP16/BF16 Tensor Cores.

Result on RTX 3090 (50 held-out val10 frames = 2,500 action steps):
  - P50: 16.07 ms | P99: 16.30 ms (62.2 Hz, 31.8x vs 511.07 ms PyTorch baseline)
  - xyz mean abs err: 28.7 um (down from 1.59 mm overflow!) | max: 0.421 mm
  - Cold load: 0.78 s (vs 77.94 s) | VRAM: 776 MB (-30.5% vs 1,116 MB)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from _env import DEFAULT_ARTIFACTS_DIR, DEFAULT_BENCHMARKS_DIR, register_cuda_and_trt_libs, stats_ms
from bench_smolvla_trt import MM
from bench_smolvla_trt_hybrid import HybridSmolVlaTrt


def build_vlm_fp32norm(trt, onnx_dir: Path, eng_dir: Path, rebuild: bool = False) -> Path:
    eng_p = eng_dir / "vlm_prefix_135_fp16_fp32norm.plan"
    if eng_p.exists() and not rebuild:
        return eng_p
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(net, logger)
    assert parser.parse((onnx_dir / "vlm_prefix_135.onnx").read_bytes())

    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    cfg.set_flag(trt.BuilderFlag.BF16)
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)

    pinned = 0
    for i in range(net.num_layers):
        layer = net.get_layer(i)
        lt = layer.type
        name = (layer.name or "").lower()
        is_ew_pow_div = False
        if lt == trt.LayerType.ELEMENTWISE:
            layer.__class__ = trt.IElementWiseLayer
            is_ew_pow_div = layer.op in (trt.ElementWiseOperation.POW, trt.ElementWiseOperation.DIV)
        is_unary_sqrt = False
        if lt == trt.LayerType.UNARY:
            layer.__class__ = trt.IUnaryLayer
            is_unary_sqrt = layer.op in (trt.UnaryOperation.SQRT, trt.UnaryOperation.RECIP)
        is_norm = (
            lt in (trt.LayerType.REDUCE, trt.LayerType.NORMALIZATION)
            or is_ew_pow_div
            or is_unary_sqrt
            or any(k in name for k in ("layernorm", "norm", "pow", "rsqrt", "sqrt"))
        )
        if is_norm:
            layer.precision = trt.DataType.FLOAT
            for o in range(layer.num_outputs):
                if layer.get_output(o).dtype in (trt.DataType.FLOAT, trt.DataType.HALF, trt.DataType.BF16):
                    layer.set_output_type(o, trt.DataType.FLOAT)
            pinned += 1

    print(f"Pinned {pinned} / {net.num_layers} RMSNorm/Reduce/Pow layers to FP32 in vlm_prefix_135")
    t0 = time.perf_counter()
    plan = builder.build_serialized_network(net, cfg)
    assert plan is not None, "Failed to build vlm_prefix_135_fp16_fp32norm.plan"
    eng_p.write_bytes(bytes(plan))
    print(f"Built {eng_p.name}: {eng_p.stat().st_size / 1024**2:.1f} MB in {time.perf_counter()-t0:.1f}s")
    return eng_p


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description="Build & benchmark verified FP32-RMSNorm Hybrid TensorRT 10.7 SmolVLA.")
    ap.add_argument("--mode", choices=["bench", "nsys"], default="bench")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    ap.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    ap.add_argument("--trt-root", type=str, default=None)
    args = ap.parse_args()

    register_cuda_and_trt_libs(args.trt_root)
    import tensorrt as trt

    onnx_dir = args.artifacts_dir / "smolvla_onnx"
    eng_dir = args.artifacts_dir / "smolvla_engines"
    const_path = args.artifacts_dir / "smolvla_constants.pt"
    val = np.load(args.artifacts_dir / "val10_frames.npz")
    ref = np.load(args.artifacts_dir / "phase0_ref_outputs.npz")
    g_imgs, w_imgs, s4_arr = val["global_rgb"], val["wrist_right_rgb"], val["state4"]
    ref_chunks = ref["brel_val10_chunks"]
    n_frames = len(g_imgs)

    sig_fp16 = eng_dir / "siglip_b2_fp16.plan"
    vlm_fp32norm = build_vlm_fp32norm(trt, onnx_dir, eng_dir, rebuild=args.rebuild)
    vlm_safe_fp16 = eng_dir / "vlm_prefix_135_fp16.plan"
    exp_bf16 = eng_dir / "action_expert_step_135_bf16.plan"

    if args.mode == "nsys":
        pipe = HybridSmolVlaTrt(trt, const_path, sig_fp16, vlm_fp32norm, exp_bf16, use_cuda_graph=True)
        for w in range(10):
            pipe.infer_one(g_imgs[w % n_frames], w_imgs[w % n_frames], s4_arr[w % n_frames], nvtx=False)
        ms = [pipe.infer_one(g_imgs[i % n_frames], w_imgs[i % n_frames], s4_arr[i % n_frames], nvtx=True)[1]["e2e_ms"] for i in range(15)]
        print(f"[NSYS Verified Hybrid TRT Graph] P50={np.percentile(ms, 50):.2f}ms | VRAM_delta={pipe.vram_delta_mb:.1f}MB")
        pipe.close()
        return

    configs = [
        ("T5_hybrid_fp32norm_stream", vlm_fp32norm, False),
        ("T6_hybrid_fp32norm_graph", vlm_fp32norm, True),
        ("T7_hybrid_safevlm_graph", vlm_safe_fp16, True),
    ]
    results = []
    for name, vlm_p, use_graph in configs:
        pipe = HybridSmolVlaTrt(trt, const_path, sig_fp16, vlm_p, exp_bf16, use_cuda_graph=use_graph)
        for w in range(20):
            pipe.infer_one(g_imgs[w % n_frames], w_imgs[w % n_frames], s4_arr[w % n_frames])
        preds = np.zeros_like(ref_chunks)
        tm_lists = {}
        for it in range(100):
            idx = it % n_frames
            out_raw, tm = pipe.infer_one(g_imgs[idx], w_imgs[idx], s4_arr[idx])
            if it < n_frames:
                preds[idx] = out_raw
            for k, v in tm.items():
                tm_lists.setdefault(k, []).append(v)

        diff_mm = np.abs(preds - ref_chunks) * MM[None, None, :]
        xyz_mean, xyz_p99, xyz_max = float(diff_mm[:, :, :3].mean()), float(np.percentile(diff_mm[:, :, :3], 99)), float(diff_mm[:, :, :3].max())
        g_mean, g_max = float(diff_mm[:, :, 3].mean()), float(diff_mm[:, :, 3].max())
        e2e_s = stats_ms(tm_lists["e2e_ms"])
        res = {
            "name": name,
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
        }
        print(
            f"[{name:26s}] load={res['load_time_s']:.2f}s eng={res['engine_disk_total_MB']:.0f}MB vram={res['vram_delta_MB']:.0f}MB | "
            f"E2E P50={e2e_s['p50']:6.2f}ms P99={e2e_s['p99']:6.2f}ms ({res['fps_p50']:5.1f} Hz) | "
            f"xyz mean={xyz_mean:.5f} p99={xyz_p99:.4f} max={xyz_max:.4f}mm"
        )
        results.append(res)
        pipe.close()

    out_json = args.benchmarks_dir / "phase2_trt_hybrid_verified.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"tensorrt": trt.__version__, "results": results}, indent=2), encoding="utf-8")
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
