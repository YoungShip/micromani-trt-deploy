"""Phase 2 (Part 3): Hybrid Per-Subgraph Mixed-Precision TensorRT 10.7 SmolVLA Runner.

Combines per-subgraph optimal TensorRT 10.7 precision:
  - SigLIP Vision (2-cam batched): FP16 (189.4 MB, 5.53 ms — 3.3x faster than BF16)
  - VLM Prefix (135 compacted):    Configurable (see bench_smolvla_trt_fp32norm.py for verified FP32-RMSNorm engine)
  - 10-Step Action Expert:         BF16 (190.2 MB, 17.95 ms stream — 2.4x faster than FP16)
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from _env import DEFAULT_ARTIFACTS_DIR, DEFAULT_BENCHMARKS_DIR, register_cuda_and_trt_libs, stats_ms
from bench_smolvla_trt import MM, gpu_resize_with_pad_2cam


def ensure_vlm_mixed_engine(trt, onnx_dir: Path, eng_dir: Path) -> Path:
    """Build unconstrained FP16+BF16 VLM engine (demonstrates FP16 RMSNorm overflow caught by val10)."""
    eng_p = eng_dir / "vlm_prefix_135_fp16bf16.plan"
    if eng_p.exists():
        return eng_p
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(net, logger)
    assert parser.parse((onnx_dir / "vlm_prefix_135.onnx").read_bytes())
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.set_flag(trt.BuilderFlag.BF16)
    t0 = time.perf_counter()
    plan = builder.build_serialized_network(net, cfg)
    assert plan is not None
    eng_p.write_bytes(bytes(plan))
    print(f"Built {eng_p.name}: {eng_p.stat().st_size / 1024**2:.1f} MB in {time.perf_counter()-t0:.1f}s")
    return eng_p


class HybridSmolVlaTrt:
    def __init__(self, trt, const_path: Path, sig_plan: Path, vlm_plan: Path, exp_plan: Path, use_cuda_graph: bool):
        self.use_cuda_graph = use_cuda_graph
        self.dev = torch.device("cuda")
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        free_before, total_vram = torch.cuda.mem_get_info()

        t_load0 = time.perf_counter()
        self.consts = torch.load(const_path, map_location="cuda", weights_only=True)
        self.num_steps = int(self.consts["num_steps"])
        self.dt = float(self.consts["dt"])
        self.time_embs = self.consts["time_embs"].contiguous()
        self.fixed_noise = self.consts["fixed_noise"].contiguous()
        self.st_mean = self.consts["state_mean"]
        self.st_std = self.consts["state_std"]
        self.act_mean = self.consts["action_mean"]
        self.act_std = self.consts["action_std"]
        self.d_mean = self.consts["delta_mean"]
        self.d_std = self.consts["delta_std"]

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

        def load_p(p: Path):
            eng = self.runtime.deserialize_cuda_engine(p.read_bytes())
            assert eng is not None, f"Failed {p}"
            return eng, eng.create_execution_context(), p.stat().st_size

        self.eng_sig, self.ctx_sig, s1 = load_p(sig_plan)
        self.eng_vlm, self.ctx_vlm, s2 = load_p(vlm_plan)
        self.eng_exp, self.ctx_exp, s3 = load_p(exp_plan)
        self.load_time_s = time.perf_counter() - t_load0
        self.engine_disk_mb = (s1 + s2 + s3) / (1024 ** 2)

        self.h_g = torch.empty((480, 640, 3), dtype=torch.uint8, pin_memory=True)
        self.h_w = torch.empty((480, 640, 3), dtype=torch.uint8, pin_memory=True)
        self.h_s4 = torch.empty((4,), dtype=torch.float32, pin_memory=True)
        self.h_out = torch.empty((50, 4), dtype=torch.float32, pin_memory=True)

        self.d_g = torch.empty((480, 640, 3), dtype=torch.uint8, device=self.dev)
        self.d_w = torch.empty((480, 640, 3), dtype=torch.uint8, device=self.dev)
        self.d_s4_mm = torch.empty((4,), dtype=torch.float32, device=self.dev)
        self.d_pix2 = torch.empty((2, 3, 512, 512), dtype=torch.float32, device=self.dev)
        self.d_img_embs = torch.empty((2, 64, 960), dtype=torch.float32, device=self.dev)
        self.d_state_pad = torch.zeros((1, 32), dtype=torch.float32, device=self.dev)
        self.d_kv_k = torch.empty((16, 1, 135, 5, 64), dtype=torch.float32, device=self.dev)
        self.d_kv_v = torch.empty((16, 1, 135, 5, 64), dtype=torch.float32, device=self.dev)
        self.d_x_t = torch.empty((1, 50, 32), dtype=torch.float32, device=self.dev)
        self.d_time_buf = torch.empty((1, 50, 720), dtype=torch.float32, device=self.dev)
        self.d_v_t = torch.empty((1, 50, 32), dtype=torch.float32, device=self.dev)
        self.d_out_mm = torch.empty((50, 4), dtype=torch.float32, device=self.dev)

        assert self.ctx_sig.set_tensor_address("pixel_values", self.d_pix2.data_ptr())
        assert self.ctx_sig.set_tensor_address("img_embs", self.d_img_embs.data_ptr())
        assert self.ctx_vlm.set_tensor_address("img_embs", self.d_img_embs.data_ptr())
        assert self.ctx_vlm.set_tensor_address("state_pad", self.d_state_pad.data_ptr())
        assert self.ctx_vlm.set_tensor_address("kv_k", self.d_kv_k.data_ptr())
        assert self.ctx_vlm.set_tensor_address("kv_v", self.d_kv_v.data_ptr())
        assert self.ctx_exp.set_tensor_address("x_t", self.d_x_t.data_ptr())
        assert self.ctx_exp.set_tensor_address("time_emb", self.d_time_buf.data_ptr())
        assert self.ctx_exp.set_tensor_address("kv_k", self.d_kv_k.data_ptr())
        assert self.ctx_exp.set_tensor_address("kv_v", self.d_kv_v.data_ptr())
        assert self.ctx_exp.set_tensor_address("v_t", self.d_v_t.data_ptr())

        self.stream = torch.cuda.Stream()
        self.graph = None
        with torch.cuda.stream(self.stream):
            self.d_g.zero_()
            self.d_w.zero_()
            self.d_s4_mm.zero_()
            for _ in range(3):
                self._run_body(self.stream.cuda_stream)
        self.stream.synchronize()

        if self.use_cuda_graph:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self._run_body(self.stream.cuda_stream)
            self.stream.synchronize()

        free_after, _ = torch.cuda.mem_get_info()
        self.vram_delta_mb = round((free_before - free_after) / (1024 ** 2), 2)
        self.vram_total_mb = round((total_vram - free_after) / (1024 ** 2), 2)

    def _run_body(self, sp: int):
        gpu_resize_with_pad_2cam(self.d_g, self.d_w, self.d_pix2)
        assert self.ctx_sig.execute_async_v3(sp)
        self.d_state_pad[0, :4].copy_((self.d_s4_mm - self.st_mean) / self.st_std)
        assert self.ctx_vlm.execute_async_v3(sp)
        self.d_x_t.copy_(self.fixed_noise)
        for step in range(self.num_steps):
            self.d_time_buf.copy_(self.time_embs[step])
            assert self.ctx_exp.execute_async_v3(sp)
            self.d_x_t.add_(self.d_v_t, alpha=self.dt)
        self.d_out_mm[:, :3].copy_(self.d_x_t[0, :, :3] * self.d_std + self.d_mean + self.d_s4_mm[:3])
        self.d_out_mm[:, 3:4].copy_(self.d_x_t[0, :, 3:4] * self.act_std[3:4] + self.act_mean[3:4])

    def infer_one(self, g_rgb, w_rgb, s4_raw, nvtx=False):
        self.h_g.copy_(torch.from_numpy(g_rgb))
        self.h_w.copy_(torch.from_numpy(w_rgb))
        self.h_s4.copy_(torch.from_numpy((s4_raw.astype(np.float64) * MM).astype(np.float32)))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if nvtx:
            torch.cuda.nvtx.range_push("Brel_TRT_Hybrid_Graph")
        if self.use_cuda_graph:
            with torch.cuda.stream(self.stream):
                self.d_g.copy_(self.h_g, non_blocking=True)
                self.d_w.copy_(self.h_w, non_blocking=True)
                self.d_s4_mm.copy_(self.h_s4, non_blocking=True)
                self.graph.replay()
                self.h_out.copy_(self.d_out_mm, non_blocking=True)
            self.stream.synchronize()
            if nvtx:
                torch.cuda.nvtx.range_pop()
            t1 = time.perf_counter()
            return self.h_out.numpy().astype(np.float64) / MM, {"e2e_ms": (t1 - t0) * 1000.0}

        ev = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
        sp = self.stream.cuda_stream
        with torch.cuda.stream(self.stream):
            ev[0].record(self.stream)
            self.d_g.copy_(self.h_g, non_blocking=True)
            self.d_w.copy_(self.h_w, non_blocking=True)
            self.d_s4_mm.copy_(self.h_s4, non_blocking=True)
            gpu_resize_with_pad_2cam(self.d_g, self.d_w, self.d_pix2)
            ev[1].record(self.stream)
            assert self.ctx_sig.execute_async_v3(sp)
            ev[2].record(self.stream)
            self.d_state_pad[0, :4].copy_((self.d_s4_mm - self.st_mean) / self.st_std)
            assert self.ctx_vlm.execute_async_v3(sp)
            ev[3].record(self.stream)
            self.d_x_t.copy_(self.fixed_noise)
            for step in range(self.num_steps):
                self.d_time_buf.copy_(self.time_embs[step])
                assert self.ctx_exp.execute_async_v3(sp)
                self.d_x_t.add_(self.d_v_t, alpha=self.dt)
            ev[4].record(self.stream)
            self.d_out_mm[:, :3].copy_(self.d_x_t[0, :, :3] * self.d_std + self.d_mean + self.d_s4_mm[:3])
            self.d_out_mm[:, 3:4].copy_(self.d_x_t[0, :, 3:4] * self.act_std[3:4] + self.act_mean[3:4])
            self.h_out.copy_(self.d_out_mm, non_blocking=True)
            ev[5].record(self.stream)
        self.stream.synchronize()
        if nvtx:
            torch.cuda.nvtx.range_pop()
        t1 = time.perf_counter()
        return self.h_out.numpy().astype(np.float64) / MM, {
            "h2d_pre": ev[0].elapsed_time(ev[1]),
            "siglip_trt": ev[1].elapsed_time(ev[2]),
            "vlm_prefix_trt": ev[2].elapsed_time(ev[3]),
            "denoise_10steps_trt": ev[3].elapsed_time(ev[4]),
            "post_d2h": ev[4].elapsed_time(ev[5]),
            "e2e_ms": (t1 - t0) * 1000.0,
        }

    def close(self):
        self.graph = None
        del self.ctx_sig, self.ctx_vlm, self.ctx_exp, self.eng_sig, self.eng_vlm, self.eng_exp, self.runtime
        gc.collect()
        torch.cuda.empty_cache()


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description="Benchmark unconstrained hybrid TRT pipeline (ablation showing FP16 RMSNorm overflow).")
    ap.add_argument("--mode", choices=["bench", "nsys"], default="bench")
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
    vlm_mix = ensure_vlm_mixed_engine(trt, onnx_dir, eng_dir)
    exp_bf16 = eng_dir / "action_expert_step_135_bf16.plan"

    if args.mode == "nsys":
        pipe = HybridSmolVlaTrt(trt, const_path, sig_fp16, vlm_mix, exp_bf16, use_cuda_graph=True)
        for w in range(10):
            pipe.infer_one(g_imgs[w % n_frames], w_imgs[w % n_frames], s4_arr[w % n_frames], nvtx=False)
        ms = [pipe.infer_one(g_imgs[i % n_frames], w_imgs[i % n_frames], s4_arr[i % n_frames], nvtx=True)[1]["e2e_ms"] for i in range(15)]
        print(f"[NSYS Hybrid TRT Graph] P50={np.percentile(ms, 50):.2f}ms | VRAM_delta={pipe.vram_delta_mb:.1f}MB")
        pipe.close()
        return

    results = []
    for name, use_graph in [("T5_trt_hybrid_stream", False), ("T6_trt_hybrid_cudagraph", True)]:
        pipe = HybridSmolVlaTrt(trt, const_path, sig_fp16, vlm_mix, exp_bf16, use_cuda_graph=use_graph)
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
            "vlm_prefix": vlm_mix.name,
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
        print(f"[{name:24s}] E2E P50={e2e_s['p50']:6.2f}ms ({res['fps_p50']:5.1f} Hz) | xyz mean={xyz_mean:.5f} max={xyz_max:.4f}mm")
        results.append(res)
        pipe.close()

    out_json = args.benchmarks_dir / "phase2_trt_hybrid.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"tensorrt": trt.__version__, "results": results}, indent=2), encoding="utf-8")
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
