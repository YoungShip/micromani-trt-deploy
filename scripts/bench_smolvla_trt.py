"""Phase 2 (Part 2): Pure TensorRT 10.7 SmolVLA (B-rel) Inference & End-to-End Benchmark.

Zero HuggingFace / LeRobot model weights loaded at runtime — loads ONLY 3 TensorRT .plan
engines + smolvla_constants.pt. Benchmarks BF16 & FP16 in both Async Stream (per-stage
breakdown) and Full-Pipeline CUDA Graph modes, verifying 50-step action chunk accuracy
on all 50 real held-out val10 frames against the Phase 0 PyTorch baseline.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from _env import DEFAULT_ARTIFACTS_DIR, DEFAULT_BENCHMARKS_DIR, register_cuda_and_trt_libs, stats_ms

MM = np.array([1e-3, 1e-3, 1e-3, 1.0], dtype=np.float64)


def gpu_resize_with_pad_2cam(cam1_u8: torch.Tensor, cam2_u8: torch.Tensor, out_buf: torch.Tensor):
    x = torch.stack([cam1_u8, cam2_u8], dim=0).permute(0, 3, 1, 2).to(torch.float32).mul_(1.0 / 255.0)
    resized = F.interpolate(x, size=(384, 512), mode="bilinear", align_corners=False)
    padded = F.pad(resized, (0, 0, 128, 0), value=0.0)
    padded.mul_(2.0).sub_(1.0)
    out_buf.copy_(padded)


class SmolVlaTrtPipeline:
    """Pure TensorRT 10.7 pipeline: SigLIP TRT -> VLM Prefix TRT -> 10-Step Action Expert TRT."""

    def __init__(self, trt, eng_dir: Path, const_path: Path, precision: str, use_cuda_graph: bool):
        self.precision = precision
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

        def load_eng(stem: str):
            p = eng_dir / f"{stem}_{precision}.plan"
            eng = self.runtime.deserialize_cuda_engine(p.read_bytes())
            assert eng is not None, f"Failed to deserialize {p}"
            return eng, eng.create_execution_context(), p.stat().st_size

        self.eng_sig, self.ctx_sig, sz_sig = load_eng("siglip_b2")
        self.eng_vlm, self.ctx_vlm, sz_vlm = load_eng("vlm_prefix_135")
        self.eng_exp, self.ctx_exp, sz_exp = load_eng("action_expert_step_135")
        self.load_time_s = time.perf_counter() - t_load0
        self.total_engine_disk_mb = (sz_sig + sz_vlm + sz_exp) / (1024 ** 2)

        # Static pinned host & GPU device buffers (zero runtime allocations)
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
                self._run_gpu_body(self.stream.cuda_stream)
        self.stream.synchronize()

        if self.use_cuda_graph:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self._run_gpu_body(self.stream.cuda_stream)
            self.stream.synchronize()

        free_after, _ = torch.cuda.mem_get_info()
        self.vram_used_mb = round((free_before - free_after) / (1024 ** 2), 2)
        self.vram_total_used_mb = round((total_vram - free_after) / (1024 ** 2), 2)

    def _run_gpu_body(self, cuda_stream_ptr: int):
        gpu_resize_with_pad_2cam(self.d_g, self.d_w, self.d_pix2)
        assert self.ctx_sig.execute_async_v3(cuda_stream_ptr)
        self.d_state_pad[0, :4].copy_((self.d_s4_mm - self.st_mean) / self.st_std)
        assert self.ctx_vlm.execute_async_v3(cuda_stream_ptr)
        self.d_x_t.copy_(self.fixed_noise)
        for step in range(self.num_steps):
            self.d_time_buf.copy_(self.time_embs[step])
            assert self.ctx_exp.execute_async_v3(cuda_stream_ptr)
            self.d_x_t.add_(self.d_v_t, alpha=self.dt)
        self.d_out_mm[:, :3].copy_(self.d_x_t[0, :, :3] * self.d_std + self.d_mean + self.d_s4_mm[:3])
        self.d_out_mm[:, 3:4].copy_(self.d_x_t[0, :, 3:4] * self.act_std[3:4] + self.act_mean[3:4])

    def infer_one(self, g_rgb: np.ndarray, w_rgb: np.ndarray, state4_raw: np.ndarray, nvtx=False):
        self.h_g.copy_(torch.from_numpy(g_rgb))
        self.h_w.copy_(torch.from_numpy(w_rgb))
        self.h_s4.copy_(torch.from_numpy((state4_raw.astype(np.float64) * MM).astype(np.float32)))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if nvtx:
            torch.cuda.nvtx.range_push(f"Brel_TRT_{self.precision}_{'graph' if self.use_cuda_graph else 'stream'}")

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
        del self.ctx_sig, self.ctx_vlm, self.ctx_exp
        del self.eng_sig, self.eng_vlm, self.eng_exp
        del self.runtime
        gc.collect()
        torch.cuda.empty_cache()


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description="Benchmark homogeneous BF16/FP16 TensorRT 10.7 SmolVLA engines.")
    ap.add_argument("--mode", choices=["bench", "nsys"], default="bench")
    ap.add_argument("--prec", choices=["bf16", "fp16"], default="bf16")
    ap.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    ap.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    ap.add_argument("--trt-root", type=str, default=None)
    args = ap.parse_args()

    register_cuda_and_trt_libs(args.trt_root)
    import tensorrt as trt

    eng_dir = args.artifacts_dir / "smolvla_engines"
    const_path = args.artifacts_dir / "smolvla_constants.pt"
    val = np.load(args.artifacts_dir / "val10_frames.npz")
    ref = np.load(args.artifacts_dir / "phase0_ref_outputs.npz")
    g_imgs, w_imgs, s4_arr = val["global_rgb"], val["wrist_right_rgb"], val["state4"]
    ref_chunks = ref["brel_val10_chunks"]
    n_frames = len(g_imgs)

    if args.mode == "nsys":
        pipe = SmolVlaTrtPipeline(trt, eng_dir, const_path, args.prec, use_cuda_graph=True)
        for w in range(10):
            pipe.infer_one(g_imgs[w % n_frames], w_imgs[w % n_frames], s4_arr[w % n_frames], nvtx=False)
        ms_list = [pipe.infer_one(g_imgs[i % n_frames], w_imgs[i % n_frames], s4_arr[i % n_frames], nvtx=True)[1]["e2e_ms"] for i in range(20)]
        print(f"[NSYS TRT {args.prec} Graph] P50={np.percentile(ms_list, 50):.2f}ms | VRAM_delta={pipe.vram_used_mb:.1f}MB")
        pipe.close()
        return

    configs = [
        ("T1_trt_bf16_stream", "bf16", False),
        ("T2_trt_bf16_cudagraph", "bf16", True),
        ("T3_trt_fp16_stream", "fp16", False),
        ("T4_trt_fp16_cudagraph", "fp16", True),
    ]
    results = []
    for name, prec, use_graph in configs:
        pipe = SmolVlaTrtPipeline(trt, eng_dir, const_path, prec, use_cuda_graph=use_graph)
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
            "precision": prec,
            "cuda_graph": use_graph,
            "load_time_s": round(pipe.load_time_s, 3),
            "engine_disk_total_MB": round(pipe.total_engine_disk_mb, 2),
            "vram_delta_MB": pipe.vram_used_mb,
            "vram_total_used_MB": pipe.vram_total_used_mb,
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
        print(f"[{name:24s}] E2E P50={e2e_s['p50']:6.2f}ms P99={e2e_s['p99']:6.2f}ms ({res['fps_p50']:5.1f} Hz) | xyz mean={xyz_mean:.5f} max={xyz_max:.4f}mm")
        results.append(res)
        pipe.close()

    out_json = args.benchmarks_dir / "phase2_trt_smolvla.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"tensorrt": trt.__version__, "results": results}, indent=2), encoding="utf-8")
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
