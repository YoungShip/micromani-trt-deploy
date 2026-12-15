# MicroMani PLR-v4 Edge TensorRT 10.7 & CUDA Acceleration Benchmark Report

> **Date**: 2026-12-16  
> **Hardware**: NVIDIA GeForce RTX 3090 (24 GiB, Ampere SM 8.6, Driver 560.94, Windows x64)  
> **Toolchain**: TensorRT 10.7.0.23 (CUDA 12.6), CUDA Toolkit 12.1 (`nvcc` SM 8.6), VS 2022 MSVC 14.40 (C++17), PyTorch 2.10.0+cu126, ONNX Runtime 1.23.2 (CUDA EP), Nsight Systems 2023.1.2  
> **Evaluation Scope**: **Offline GPU inference & numerical parity benchmark only** — zero live robot arm/gripper actuation.  
> **Evaluation Data**:
> - `val10_frames.npz`: 50 real frames sampled evenly across 10 held-out validation episodes (2,500 action steps for `B-rel`)
> - `plr_check.npz`: Training-vs-deploy golden verification crops (6 for `E`, 6 for `C`)
> - `calib_wrist_200.npz`: 200 wrist-camera frames strictly from disjoint training episodes (zero overlap with `val10`) for INT8 PTQ calibration

---

## 1. Executive Summary

| Model / Pipeline | Baseline (PyTorch Eager) | Optimized Implementation | P50 Latency | P99 Latency | Throughput | Speedup | VRAM / DevMem | Accuracy vs PyTorch Baseline |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **`E`** (`eye_img_state`, ResNet-18+state) | 4.579 ms (P99 6.802 ms) | **C++17 TRT FP16 + Fused CUDA Kernel + CUDA Graph** | **0.292 ms** | **0.424 ms** | **3,425 Hz** | **15.7x** | 22.3 MB eng / 2.2 MB dev (vs 61.6 MB) | `val10` mean **0.46 μm**, max **2.86 μm** |
| **`E`** (INT8 + FP32 Head) | 4.579 ms | **C++17 TRT INT8 PTQ (FP32 head) + Fused CUDA + Graph** | **0.231 ms** | **0.364 ms** | **4,329 Hz** | **19.8x** | 12.4 MB eng / 0.6 MB dev | `val10` mean 13.0 μm, max 82.5 μm |
| **`C`** (`confirm_full`, ResNet-18 binary) | 4.295 ms (P99 6.714 ms) | **C++17 TRT FP16 + Fused CUDA Kernel + CUDA Graph** | **0.287 ms** | **0.438 ms** | **3,484 Hz** | **15.0x** | 22.1 MB eng / 2.6 MB dev (vs 61.1 MB) | `val10` **50/50 (100%)** verdict match, max Δp 0.0093 |
| **`C`** (INT8 PTQ) | 4.295 ms | **C++17 TRT INT8 PTQ + Fused CUDA + Graph** | **0.226 ms** | **0.401 ms** | **4,425 Hz** | **19.0x** | 11.6 MB eng / 0.6 MB dev | `val10` 49/50 verdict match, max Δp 0.0527 |
| **`B-rel`** (SmolVLA 403M, 10-step Flow Matching) | 511.07 ms (P99 587.27 ms, 1.96 Hz) | **Hybrid TRT 10.7 (SigLIP FP16 + VLM FP16/BF16 FP32-RMSNorm + Expert BF16) + Full CUDA Graph** | **16.07 ms** | **16.30 ms** | **62.2 Hz** | **31.8x** | **776 MB** (-30.5% vs 1,116 MB; load 77.94s → **0.78s**) | `val10` 50f (2,500 steps) `xyz` mean **28.7 μm**, P99 **0.177 mm**, max **0.421 mm** |

---

## 2. Phase 0: Baseline Profiling & Nsight Systems Root-Cause Analysis

Measured with [`scripts/profile_phase0.py`](../scripts/profile_phase0.py) (decomposed forward verified `0.000000` max abs diff against official `policy.predict_action_chunk`) and captured via `nsys profile --trace=cuda,nvtx`:

### 2.1 `B-rel` Stage Breakdown (50 `val10` frames, warmup 10)
| Stage | P50 (ms) | Share | P99 (ms) | Notes |
|---|---:|---:|---:|---|
| `s1_cpu_pre_h2d` | 6.684 | 1.3% | 10.075 | Re-tokenizes constant prompt + CPU tensor conversions every frame |
| `s2_prepare_imgs_state` | 0.707 | 0.1% | 2.263 | Sequential `resize_with_pad` to 512×512 |
| `s3_siglip_vision` | 28.605 | 5.6% | 45.888 | 2 cameras run sequentially; dynamic `bucketize` + boolean scatter per frame |
| `s4_lang_state_prefix_asm` | 0.984 | 0.2% | 1.963 | 177-token prefix includes 42 dead language padding tokens |
| `s5_vlm_prefix_prefill` | 50.523 | 9.9% | 60.154 | 16 VLM layers eager attention + unused layer-15 FFN/o_proj |
| **`s6_denoise_10steps`** | **415.637** | **81.3%** | **484.270** | **Main bottleneck**: 10×16 layers eager FP32 `lm_expert` + 80× redundant odd-layer KV projections + per-step `apply_rope` (`sin/cos/arange/cumsum`) |
| `s7_rel_post_d2h` | 1.145 | 0.2% | 2.243 | `rel_to_abs` + postprocess + D2H |
| **Total E2E** | **511.071** | **100%** | **587.275** | **1.96 Hz**, Peak VRAM **1,116.07 MB** alloc / 1,142.0 MB res, cold load **77.94 s** |

### 2.2 Two Hardware-Proven Bottlenecks from Nsight Systems
1. **Severe CPU/WDDM Launch-Bound Overhead**: `cudaLaunchKernel` was called **198,103 times** across the short capture (~13,000+ launches per `B-rel` frame), consuming **62.6% of total CUDA API time** (avg `20.0 μs` CPU dispatch per launch vs `2–8 μs` tiny elementwise kernels).
2. **FP32 Non-TensorCore `sgemm` Dominance**: Production inference inherited a training-time FP32 Action Expert guard (keeping the 98.2M `lm_expert` in FP32 to avoid BF16 AdamW underflow). Consequently, **47.1% of total GPU kernel time** went to non-TensorCore FP32 `ampere_sgemm` kernels (`#1 22.3%`, `#2 13.0%`, `#4 4.6%`, `#5 4.6%`, `#12 2.2%`).

---

## 3. Phase 1: Pure C++17 TensorRT 10.7 + Fused CUDA Kernel for `E` & `C`

Zero-Python C++17 executable ([`cpp/`](../cpp/), CMake + Ninja, MSVC 14.40 + CUDA 12.1 `sm_86`, TensorRT 10.7 `IBuilder`/`IRuntime`/`enqueueV3`):
- **Fused CUDA Kernel ([`cpp/preprocess_kernel.cu`](../cpp/preprocess_kernel.cu))**: `32×8` warp-aligned 2D thread block fusing ROI crop `(252, 204, 256, 192)` from raw `480×640×3 uint8` RGB + precomputed FMA ImageNet normalization `fmaf(v, 1/(255*std), -mean/std)` + coalesced planar `HWC → NCHW` into **31–35 μs** (vs `393 μs` CPU crop + 4 eager PyTorch GPU ops = **12.7x faster**).
- **Async Pipeline & CUDA Graph ([`cpp/trt_engine.hpp`](../cpp/trt_engine.hpp))**: Pinned Host Memory (`cudaMallocHost`), dedicated non-blocking `cudaStream_t`, TensorRT 10.7 `setTensorAddress` + `enqueueV3`, and full-chain CUDA Graph capture (`H2D + fused kernel + enqueueV3 + D2H` in 1 launch).
- **INT8 PTQ Calibrator ([`cpp/int8_calibrator.hpp`](../cpp/int8_calibrator.hpp))**: Custom `IInt8EntropyCalibrator2` calibrated on 200 disjoint training wrist-camera frames using the same fused CUDA kernel.

### 3.1 `E` & `C` Full Precision/Latency Matrix (50 warmup, 500 iters; [`phase1_cpp_ec.json`](./phase1_cpp_ec.json))
| Model | Precision | Engine / DevMem | `plr_check` Max Err | `val10` (50f) Mean / Max Err | Stream P50 (P99) | **Graph P50 (P99)** | Speedup |
|---|---|---:|---:|---|---:|---:|---:|
| `E` | PyTorch FP32/TF32 | 45.3 / 61.6 MB | 0.00024 mm | Ref | 4.579 (6.802) ms | — | 1.0x |
| `E` | C++ TRT **FP32** | 71.1 / 4.5 MB | 0.00035 mm | 0.12 μm / 0.87 μm | 0.832 (1.053) ms | **0.725 (0.912) ms** | 6.3x |
| **`E`** | **C++ TRT FP16 (Recommended)** | **22.3 / 2.2 MB** | **0.00119 mm** | **0.46 μm / 2.86 μm** | 0.429 (1.496) ms | **0.292 (0.424) ms** | **15.7x** |
| `E` | C++ TRT INT8 PTQ | 12.3 / 0.6 MB | 0.04724 mm | 13.1 μm / 96.0 μm | 0.404 (1.543) ms | **0.233 (0.389) ms** | 19.7x |
| `E` | C++ TRT INT8 + FP32 Head | 12.4 / 0.6 MB | 0.04934 mm | 13.0 μm / 82.5 μm (-14% max) | 0.433 (0.969) ms | **0.231 (0.364) ms** | 19.8x |
| `C` | PyTorch FP32/TF32 | 44.8 / 61.1 MB | 0.000001 | Ref (50/50) | 4.295 (6.714) ms | — | 1.0x |
| `C` | C++ TRT **FP32** | 70.7 / 4.5 MB | 0.00000 | 0.00009 / 0.00189 (50/50) | 0.833 (1.037) ms | **0.722 (0.870) ms** | 5.9x |
| **`C`** | **C++ TRT FP16 (Recommended)** | **22.1 / 2.6 MB** | **0.00001** | **0.00033 / 0.00929 (50/50)** | 0.448 (1.479) ms | **0.287 (0.438) ms** | **15.0x** |
| `C` | C++ TRT INT8 PTQ | 11.6 / 0.6 MB | 0.00001 | 0.00336 / 0.05272 (49/50) | 0.390 (1.012) ms | **0.226 (0.401) ms** | 19.0x |

**Engineering Trade-Off**: CUDA Graph cuts WDDM P99 tail latency by **3.5x** (`1.496 → 0.424 ms`). On RTX 3090, **FP16 + CUDA Graph** is the optimal deployment point (`0.29 ms` each, `0.46 μm` alignment error, `100%` confirm verdict match), whereas INT8 PTQ causes 1/50 boundary flip on safety-critical `C` while offering a `12 MB` low-memory fallback for constrained edge SoCs.

---

## 4. Phase 2: SmolVLA (`B-rel`) End-to-End Acceleration & Progressive Ablation

### 4.1 Architectural & Graph Optimizations
1. **Static Vision Position Embedding**: Extracted exact 512×512 `position_embedding(static_pos_ids)` once, eliminating HuggingFace's per-frame `bucketize` + boolean masked scatter (unblocking both CUDA Graph capture and ONNX/TRT export) and batching 2 cameras `[2, 3, 512, 512]` into a single SigLIP pass.
2. **Zero-Loss Prefix Padding Compaction (`177 → 135` tokens, -23.7%)**: For the fixed micro-assembly task prompt (`"Pick and place micro component"`), 42 of 48 language tokens are constant padding (`mask=False`). Compacting them preserves identical `position_ids` (`0..134`) and mathematically identical attention distributions while cutting VLM prefill & all 10 Action Expert KV reads by 24%.
3. **Odd-Layer Cross-Attention KV Pre-Projection + Dead Layer-15 FFN Pruning**: Moved the 8 odd cross-attention layers' `expert.k_proj / v_proj` from the 10-step denoising loop (80 projections/frame) into the VLM prefix stage (8 projections/frame), and pruned unused layer-15 VLM `o_proj + FFN`.
4. **Static Prompt / RoPE / Mask / Timestep Caching + Zero-Weight Runtime**: Precomputed constant language embeddings, RoPE `cos/sin`, additive masks, and 10 timestep embeddings into `smolvla_constants.pt`. Runtime loads only 3 `.plan` engines (`667 MB` total) in **0.78 s** with zero HuggingFace/LeRobot model weights in memory.
5. **Hybrid Subgraph Precision + FP32-RMSNorm Overflow Fix**:
   - `SigLIP`: **TRT FP16** (`189.4 MB`, `5.53 ms` — 3.3x faster & 2x smaller than BF16).
   - `Action Expert`: **TRT BF16** (`190.2 MB`, `17.95 ms` stream — 2.4x faster & 2x smaller than FP16 which partially fell back to FP32).
   - `VLM Prefix`: Naive `FP16+BF16` compressed `572.8 → 287.0 MB` (`2.24 ms`) but triggered **FP16 overflow inside `LlamaRMSNorm` (`Pow/ReduceMean`)** because SmolVLA scales image embeddings by `sqrt(960)=31.0` (`x² > 65,504`), causing `1.59 mm` mean / `10.41 mm` max drift. Pinning **418 / 3,868** RMSNorm/Reduce/Pow/Sqrt layers to `FP32` via TensorRT `OBEY_PRECISION_CONSTRAINTS` completely eliminated the overflow (`1.59 mm → 0.0287 mm`) with **zero latency cost** (`16.09 → 16.07 ms`).

### 4.2 Progressive Ablation Table (`val10` 50 real frames = 2,500 action steps vs Phase 0 reference)
| Stage / Config | Load (s) | VRAM (MB) | P50 (ms) | P99 (ms) | FPS (Hz) | Speedup | `xyz` Mean / P99 / Max Err (mm) | Gripper Mean / Max Err (mm) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **P0: Official PyTorch Eager Baseline** | 77.94 | 1,116 | 511.07 | 587.27 | 1.96 | 1.0x | Ref (`0.00000`) | Ref (`0.0000`) |
| A1: PyTorch Opt FP32 Eager (135-tok, Odd-KV, SDPA) | — | 1,139 | 259.27 | 291.95 | 3.9 | 2.0x | 0.0246 / 0.1956 / 0.4820 | 0.0350 / 1.5406 |
| A2: PyTorch Opt BF16 Eager (still launch-bound!) | — | 952 | 278.33 | 295.28 | 3.6 | 1.8x | 0.0240 / 0.1908 / 0.5004 | 0.0378 / 0.7841 |
| A3: PyTorch Opt BF16 + Full CUDA Graph | — | 961 | 34.70 | 35.23 | 28.8 | 14.7x | 0.0240 / 0.1908 / 0.5004 | 0.0378 / 0.7841 |
| A4: PyTorch Opt FP16 + Full CUDA Graph | — | 972 | 33.71 | 33.83 | 29.7 | 15.2x | 0.0223 / 0.1662 / 0.4847 | 0.0320 / 1.4634 |
| T1: Pure TRT 10.7 BF16 (Stream) | 1.12 | 1,516 | 42.98 | 47.29 | 23.3 | 11.9x | 0.0270 / 0.1614 / 0.4084 | 0.0535 / 1.6104 |
| T2: Pure TRT 10.7 BF16 + Full CUDA Graph | 1.11 | 1,480 | 31.75 | 32.17 | 31.5 | 16.1x | 0.0270 / 0.1614 / 0.4084 | 0.0535 / 1.6104 |
| T4: Pure TRT 10.7 FP16 + Full CUDA Graph | 1.07 | 1,248 | 23.42 | 23.58 | 42.7 | 21.8x | 0.0268 / 0.1651 / 0.3745 | 0.0441 / 1.3411 |
| *T6-raw: Hybrid TRT (unconstrained FP16 RMSNorm — FAIL)* | 0.79 | 776 | 16.09 | 16.24 | 62.1 | 31.8x | *1.5936 / 8.2621 / 10.4099 (overflow!)* | *4.6764 / 22.6852* |
| **T6-verified: Hybrid TRT + FP32-RMSNorm + Full Graph** | **0.78** | **776** | **16.07** | **16.30** | **62.2** | **31.8x** | **0.0287 / 0.1765 / 0.4214** | **0.0520 / 1.5558** |

### 4.3 Nsight Systems Before vs After
| Hardware Metric | Phase 0 Baseline | Phase 2 Verified Hybrid TRT + Graph |
|---|---|---|
| Steady-state launches per `B-rel` frame | ~13,000+ `cudaLaunchKernel` (62.6% of CUDA API time) | **1 `cudaGraphLaunch` / frame** |
| Non-TensorCore FP32 `ampere_sgemm` share | **47.1%** of total GPU kernel time | **0%** in Top 20 kernels |
| Top GPU kernels | `ampere_sgemm` + unfused `sin`/`cos`/`pow`/`rsqrt`/`copy` | Ampere `tensor16x8x16` BF16/FP16 XMMA, Myelin fused `_gemm_mha_v2`, fused RMSNorm & RoPE |
| Profiled E2E median (under `nsys`) | 763.25 ms (`StdDev 67.8 ms`) | **16.10 ms (`StdDev 0.15 ms`)** |
