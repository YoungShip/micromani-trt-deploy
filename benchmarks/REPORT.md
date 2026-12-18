# MicroMani PLR-v4 Dual-Platform TensorRT 10.x & CUDA Benchmark Report

> **Dates**: 2026-12-16 (RTX 3090) & 2026-12-17–18 (Jetson AGX Orin)  
> **Platform 1 (Workstation IPC)**: NVIDIA GeForce RTX 3090 (24 GiB, Ampere SM 8.6, Driver 560.94, Windows x64), TensorRT `10.7.0.23` (CUDA 12.6), CUDA Toolkit 12.1 (`nvcc` SM 8.6), VS 2022 MSVC 14.40 (C++17), PyTorch `2.10.0+cu126`, ONNX Runtime `1.23.2`, Nsight Systems `2023.1.2`  
> **Platform 2 (Embedded Edge SoC)**: NVIDIA Jetson AGX Orin Developer Kit (64 GB Unified LPDDR5, Ampere SM 8.7, `MAXN` mode, Ubuntu 22.04.5 LTS aarch64, L4T R36.5.0), TensorRT `10.3.0`, CUDA `12.6` (`nvcc 12.6.68` SM 8.7), GCC `11.4.0` (C++17), CMake `3.22.1`, PyTorch `2.5.0a0+872d972e41.nv24.08`  
> **Evaluation Scope**: **Offline GPU inference & numerical parity benchmark only** — zero live robot arm/gripper actuation.  
> **Evaluation Data** (identical across both platforms):
> - `val10_frames.npz`: 50 real frames sampled evenly across 10 held-out validation episodes (2,500 action steps for `B-rel`)
> - `plr_check.npz`: Training-vs-deploy golden verification crops (6 for `E`, 6 for `C`)
> - `calib_wrist_200.npz`: 200 wrist-camera frames strictly from disjoint training episodes (zero overlap with `val10`) for INT8 PTQ calibration

---

## 1. Dual-Platform Executive Summary

### 1.1 Platform 1 — RTX 3090 (Windows x64, SM 8.6, TensorRT 10.7)

| Model / Pipeline | Baseline (PyTorch Eager) | Optimized Implementation | P50 Latency | P99 Latency | Throughput | Speedup | VRAM / DevMem | Accuracy vs PyTorch Baseline |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **`E`** (`eye_img_state`, ResNet-18+state) | 4.579 ms (P99 6.802 ms) | **C++17 TRT FP16 + Fused CUDA Kernel + CUDA Graph** | **0.292 ms** | **0.424 ms** | **3,425 Hz** | **15.7x** | 22.3 MB eng / 2.2 MB dev (vs 61.6 MB) | `val10` mean **0.46 μm**, max **2.86 μm** |
| **`E`** (INT8 + FP32 Head) | 4.579 ms | **C++17 TRT INT8 PTQ (FP32 head) + Fused CUDA + Graph** | **0.231 ms** | **0.364 ms** | **4,329 Hz** | **19.8x** | 12.4 MB eng / 0.6 MB dev | `val10` mean 13.0 μm, max 82.5 μm |
| **`C`** (`confirm_full`, ResNet-18 binary) | 4.295 ms (P99 6.714 ms) | **C++17 TRT FP16 + Fused CUDA Kernel + CUDA Graph** | **0.287 ms** | **0.438 ms** | **3,484 Hz** | **15.0x** | 22.1 MB eng / 2.6 MB dev (vs 61.1 MB) | `val10` **50/50 (100%)** verdict match, max Δp 0.0093 |
| **`C`** (INT8 PTQ) | 4.295 ms | **C++17 TRT INT8 PTQ + Fused CUDA + Graph** | **0.226 ms** | **0.401 ms** | **4,425 Hz** | **19.0x** | 11.6 MB eng / 0.6 MB dev | `val10` 49/50 verdict match, max Δp 0.0527 |
| **`B-rel`** (SmolVLA 403M, 10-step Flow Matching) | 511.07 ms (P99 587.27 ms, 1.96 Hz) | **Hybrid TRT 10.7 (SigLIP FP16 + VLM FP16/BF16 FP32-RMSNorm + Expert BF16) + Full CUDA Graph** | **16.07 ms** | **16.30 ms** | **62.2 Hz** | **31.8x** | **776 MB** (-30.5% vs 1,116 MB; load 77.94s → **0.78s**) | `val10` 50f (2,500 steps) `xyz` mean **28.7 μm**, P99 **0.177 mm**, max **0.421 mm** |

### 1.2 Platform 2 — Jetson AGX Orin 64 GB (Linux aarch64, SM 8.7, TensorRT 10.3, `MAXN`)

| Model / Pipeline | Orin Native Baseline | Optimized Implementation | P50 Latency | P99 Latency | Throughput | Speedup (Same-HW) | Engine / Telemetry | Accuracy vs Phase 0 PyTorch Ref |
|---|---:|---|---:|---:|---:|---:|---|---|
| **`E`** (`eye_img_state`) | 6.458 ms (P99 6.972 ms) | **C++17 TRT 10.3 FP16 + Fused CUDA Kernel + Graph** | **1.008 ms** | **1.066 ms** | **993 Hz** | **6.41x** | 21.9 MB eng / 2.25 MB dev | `val10` mean **0.47 μm**, max **3.69 μm** |
| **`E`** (INT8 + FP32 Head) | 6.458 ms | **C++17 TRT 10.3 INT8 PTQ (FP32 head) + Fused CUDA + Graph** | **0.822 ms** | **0.848 ms** | **1,216 Hz** | **7.85x** | 11.5 MB eng / 0.56 MB dev | `val10` mean 13.0 μm, max 82.4 μm |
| **`C`** (`confirm_full`) | 6.106 ms (P99 6.943 ms) | **C++17 TRT 10.3 FP16 + Fused CUDA Kernel + Graph** | **0.992 ms** | **1.042 ms** | **1,008 Hz** | **6.15x** | 21.6 MB eng / 2.25 MB dev | `val10` **50/50 (100%)** verdict match, max Δp 0.0068 |
| **`C`** (INT8 PTQ) | 6.106 ms | **C++17 TRT 10.3 INT8 PTQ + Fused CUDA + Graph** | **0.804 ms** | **1.121 ms** | **1,244 Hz** | **7.60x** | 11.1 MB eng / 0.56 MB dev | `val10` 49/50 verdict match, max Δp 0.0528 |
| **`B-rel`** (SmolVLA 403M, 10-step Flow Matching) | 548.05 ms (P99 556.93 ms, 1.82 Hz) | **Hybrid TRT 10.3 (SigLIP FP16 + VLM FP16/BF16 FP32-RMSNorm + Expert BF16) + Full CUDA Graph** | **47.43 ms** | **48.75 ms** | **21.09 Hz** | **11.56x** *(12.9x vs BF16 eager)* | **665.9 MB** `.plan` (**0.58 s** vs 23.04 s load, **40.1x**); `GR3D ~55% → 99%`, `~41°C`, `~34.7 W` GPU+SoC | `val10` 50f (2,500 steps) `xyz` mean **30.4 μm**, P99 **0.189 mm**, max **1.134 mm** |

> **Methodology Note**: We strictly avoid cross-hardware speedup ratios (e.g., never dividing RTX 3090 PyTorch latency by Orin TRT latency). Every model (`E`, `C`, and `B-rel` SmolVLA) now has its own **same-hardware native PyTorch Eager baseline** on both RTX 3090 (`31.8x` / `15.7x` / `15.0x`) and Jetson AGX Orin (`11.56x` / `6.41x` / `6.15x`; see [`orin_phase0_ec_pytorch.json`](./orin_phase0_ec_pytorch.json) and [`orin_phase0_smolvla_pytorch.json`](./orin_phase0_smolvla_pytorch.json)).

---

## 2. Phase 0: Baseline Profiling & Nsight Systems Root-Cause Analysis (RTX 3090)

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

## 3. Phase 1: Pure C++17 TensorRT 10.x + Fused CUDA Kernel for `E` & `C`

Zero-Python C++17 executable ([`cpp/`](../cpp/)) compiled natively on both Windows x64 (MSVC 14.40 + CUDA 12.1 `sm_86` + TRT 10.7) and Linux aarch64 (GCC 11.4 + CUDA 12.6 `sm_87` + TRT 10.3):
- **Fused CUDA Kernel ([`cpp/preprocess_kernel.cu`](../cpp/preprocess_kernel.cu))**: `32×8` warp-aligned 2D thread block fusing ROI crop `(252, 204, 256, 192)` from raw `480×640×3 uint8` RGB + precomputed FMA ImageNet normalization `fmaf(v, 1/(255*std), -mean/std)` + coalesced planar `HWC → NCHW` in **31–35 μs** on RTX 3090 (**12.7x** vs `393 μs` PyTorch) and **26–27 μs** on Jetson AGX Orin (**14.8–15.8x** vs `378–432 μs` Orin PyTorch).
- **Async Pipeline & CUDA Graph ([`cpp/trt_engine.hpp`](../cpp/trt_engine.hpp))**: Pinned Host Memory (`cudaMallocHost`), dedicated non-blocking `cudaStream_t`, TensorRT 10 `setTensorAddress` + `enqueueV3`, and full-chain CUDA Graph capture (`H2D + fused kernel + enqueueV3 + D2H` in 1 launch).
- **INT8 PTQ Calibrator ([`cpp/int8_calibrator.hpp`](../cpp/int8_calibrator.hpp))**: Custom `IInt8EntropyCalibrator2` calibrated on 200 disjoint training wrist-camera frames using the same fused CUDA kernel.

### 3.1 RTX 3090 Full Precision/Latency Matrix (50 warmup, 500 iters; [`phase1_cpp_ec.json`](./phase1_cpp_ec.json))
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

### 3.2 Jetson AGX Orin Full Precision/Latency Matrix (50 warmup, 500 iters; [`orin_phase0_ec_pytorch.json`](./orin_phase0_ec_pytorch.json), [`orin_phase1_cpp_ec.json`](./orin_phase1_cpp_ec.json))
| Model | Precision | Engine / DevMem | `plr_check` Max Err | `val10` (50f) Mean / Max Err | Fused Pre P50 | Stream P50 (P99) | **Graph P50 (P99)** | Speedup (vs Orin PT) |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `E` | Orin PyTorch FP32 (Native) | — | 0.00026 mm | Ref | 0.432 ms | 6.458 (6.972) ms | — | 1.0x |
| `E` | C++ TRT 10.3 **FP32** | 43.4 / 4.5 MB | 0.00040 mm | 0.13 μm / 0.84 μm | 0.020 ms | 1.936 (2.349) ms | **1.091 (1.345) ms** | 5.92x |
| **`E`** | **C++ TRT 10.3 FP16 (Recommended)** | **21.9 / 2.3 MB** | **0.00143 mm** | **0.47 μm / 3.69 μm** | **0.027 ms** | 1.822 (2.117) ms | **1.008 (1.066) ms** | **6.41x** |
| `E` | C++ TRT 10.3 INT8 PTQ | 11.7 / 0.6 MB | 0.04932 mm | 13.0 μm / 82.4 μm | 0.033 ms | 1.441 (1.472) ms | **0.829 (0.898) ms** | 7.79x |
| `E` | C++ TRT 10.3 INT8 + FP32 Head | 11.5 / 0.6 MB | 0.04932 mm | 13.0 μm / 82.4 μm | 0.031 ms | 1.428 (1.450) ms | **0.822 (0.848) ms** | 7.85x |
| `C` | Orin PyTorch FP32 (Native) | — | 0.000001 | Ref (50/50) | 0.378 ms | 6.106 (6.943) ms | — | 1.0x |
| `C` | C++ TRT 10.3 **FP32** | 42.9 / 4.5 MB | 0.00000 | 0.00013 / 0.00233 (50/50) | 0.019 ms | 1.922 (2.353) ms | **1.089 (1.284) ms** | 5.60x |
| **`C`** | **C++ TRT 10.3 FP16 (Recommended)** | **21.6 / 2.3 MB** | **0.00001** | **0.00041 / 0.00683 (50/50)** | **0.026 ms** | 1.437 (2.068) ms | **0.992 (1.042) ms** | **6.15x** |
| `C` | C++ TRT 10.3 INT8 PTQ | 11.1 / 0.6 MB | 0.00002 | 0.00336 / 0.05276 (49/50) | 0.031 ms | 1.361 (1.409) ms | **0.804 (1.121) ms** | 7.60x |

**Cross-Platform Engineering Trade-Off**:
- CUDA Graph cuts tail latency drastically on both OSes: **3.5x P99 reduction** on Windows WDDM (`1.496 → 0.424 ms`) and **~2.0x P99 reduction** on Jetson Linux (`2.117 → 1.066 ms` on `E` FP16; `2.068 → 1.042 ms` on `C` FP16).
- On both RTX 3090 and Jetson AGX Orin, **FP16 + CUDA Graph** is the optimal operating point (`0.29 ms` on 3090 / `~1.0 ms` on Orin, `0.46–0.47 μm` alignment error, **50/50 (100%)** verdict match on `C`). Consistently across both platforms, INT8 PTQ reproduces the exact same 1/50 boundary flip on safety-critical `C` (`49/50`) while halving engine size to `~11–12 MB`.

---

## 4. Phase 2: SmolVLA (`B-rel`) End-to-End Acceleration & Cross-Platform Verification

### 4.1 Architectural & Graph Optimizations
1. **Static Vision Position Embedding**: Extracted exact 512×512 `position_embedding(static_pos_ids)` once, eliminating HuggingFace's per-frame `bucketize` + boolean masked scatter (unblocking both CUDA Graph capture and ONNX/TRT export) and batching 2 cameras `[2, 3, 512, 512]` into a single SigLIP pass.
2. **Zero-Loss Prefix Padding Compaction (`177 → 135` tokens, -23.7%)**: For the fixed micro-assembly task prompt (`"Pick and place micro component"`), 42 of 48 language tokens are constant padding (`mask=False`). Compacting them preserves identical `position_ids` (`0..134`) and mathematically identical attention distributions while cutting VLM prefill & all 10 Action Expert KV reads by 24%.
3. **Odd-Layer Cross-Attention KV Pre-Projection + Dead Layer-15 FFN Pruning**: Moved the 8 odd cross-attention layers' `expert.k_proj / v_proj` from the 10-step denoising loop (80 projections/frame) into the VLM prefix stage (8 projections/frame), and pruned unused layer-15 VLM `o_proj + FFN`.
4. **Static Prompt / RoPE / Mask / Timestep Caching + Zero-Weight Runtime**: Precomputed constant language embeddings, RoPE `cos/sin`, additive masks, and 10 timestep embeddings into `smolvla_constants.pt`. Runtime loads only 3 `.plan` engines (`~666–667 MB` total) in **0.78 s** (RTX 3090) / **0.58 s** (Orin) with zero HuggingFace/LeRobot model weights in memory.
5. **Hybrid Subgraph Precision + FP32-RMSNorm Overflow Fix**:
   - `SigLIP`: **TRT FP16** (`189 MB` — 3.3x faster & 2x smaller than BF16).
   - `Action Expert`: **TRT BF16** (`190 MB` — 2.4x faster & 2x smaller than FP16 which partially fell back to FP32).
   - `VLM Prefix`: Naive `FP16+BF16` compressed `572.8 → 287.0 MB` but triggered **FP16 overflow inside `LlamaRMSNorm` (`Pow/ReduceMean`)** because SmolVLA scales image embeddings by `sqrt(960)=31.0` (`x² > 65,504`), causing `1.59 mm` mean / `10.41 mm` max drift. Pinning **418** RMSNorm/Reduce/Pow/Sqrt layers to `FP32` via TensorRT `OBEY_PRECISION_CONSTRAINTS` completely eliminated the overflow (`1.59 mm → 28.7 μm` on 3090, `30.4 μm` on Orin) with **zero latency cost**.

### 4.2 RTX 3090 Progressive Ablation Table (`val10` 50 real frames = 2,500 action steps)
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

### 4.3 Jetson AGX Orin Native PyTorch Baseline vs TensorRT 10.3 Verification ([`orin_phase0_smolvla_pytorch.json`](./orin_phase0_smolvla_pytorch.json), [`orin_phase2_trt_smolvla.json`](./orin_phase2_trt_smolvla.json))

We measured the exact production SmolVLA (`B-rel`) PyTorch Eager baseline natively on Jetson AGX Orin (`O0`, VLM BF16 + Action Expert FP32, verified `0.000000` decomposed-vs-official diff and `22.0 μm` mean parity vs RTX 3090 Phase 0; plus `O0b`, native BF16 eager), then built the 3 static ONNX subgraphs natively on Orin (`SM 8.7`, TensorRT `10.3.0`: `siglip_b2_fp16.plan` `188.85 MB` / `46.8 s`; `action_expert_step_135_bf16.plan` `190.02 MB` / `88.4 s`; `vlm_prefix_135_fp16_fp32norm.plan` `287.02 MB` / `94.6 s`, pinning `418 / 3,805` RMSNorm/Reduce/Pow layers to FP32; total `.plan` disk size **`665.89 MB`**):

| Configuration (Jetson AGX Orin `MAXN`) | Cold Load | Alloc / `.plan` | P50 (ms) | P99 (ms) | FPS (Hz) | Speedup (Same-HW) | `xyz` Mean / P99 / Max Err (mm) | Gripper Mean / Max Err (mm) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`O0`: Orin PyTorch Eager Baseline (Prod FP32 Expert)** | 23.04 s | 1,115 MB alloc | 548.05 | 556.93 | 1.82 | 1.0x | 0.0220 / 0.1709 / 0.7014 *(vs 3090 ref)* | — |
| `O0b`: Orin PyTorch Eager BF16 (ARM launch-bound proof) | 22.09 s | 925 MB alloc | 613.67 | 635.56 | 1.63 | 0.89x | 0.0219 / 0.1729 / 0.7019 *(vs 3090 ref)* | — |
| `O1`: Hybrid TRT 10.3 + FP32-RMSNorm (Async Stream) | 0.657 s | 665.89 MB `.plan` | 53.86 | 54.33 | 18.57 | 10.18x | 0.0304 / 0.1888 / 1.1335 | 0.0561 / 2.2642 |
| **`O2`: Hybrid TRT 10.3 + FP32-RMSNorm + Full CUDA Graph** | **0.575 s** | **665.89 MB `.plan`** | **47.43** | **48.75** | **21.09** | **11.56x** *(12.94x vs O0b)* | **0.0304 / 0.1888 / 1.1335** | **0.0561 / 2.2642** |

- **Orin Stage Breakdown — Before (`O0` PyTorch Eager) vs After (`O1`/`O2` Hybrid TRT)**:
  - `O0` PyTorch Eager P50 (`548.05 ms`): `s1_cpu_pre_h2d 4.48 ms (0.8%)` → `s2_prepare 0.97 ms (0.2%)` → `s3_siglip_vision 67.32 ms (12.3%)` → `s4_prefix_asm 1.30 ms (0.2%)` → `s5_vlm_prefix 48.71 ms (8.9%)` → **`s6_denoise_10steps 422.94 ms (77.2%)`** → `s7_post_d2h 1.89 ms (0.3%)`. Just like RTX 3090 `A2`, switching eager PyTorch to BF16 (`O0b`) on ARM is **slower** (`548.05 → 613.67 ms`) because extra cast/dispatch overhead worsens severe ARM CPU kernel launch starvation.
  - `O1` Hybrid TRT Stream P50 (`53.86 ms`, **10.18x**): `h2d_pre 0.82 ms` → `siglip_trt 20.97 ms` (**3.2x**) → `vlm_prefix_trt 5.10 ms` (**9.6x**) → `denoise_10steps_trt 26.80 ms` (**15.8x**) → `post_d2h 0.03 ms`; Full CUDA Graph (`O2`) cuts another **11.9%** (`53.86 → 47.43 ms`, **21.09 Hz**, **11.56x** overall, **40.1x** faster cold load `23.04 s → 0.575 s`).
- **Orin `tegrastats` Hardware Proof — ARM Launch-Bound (`O0`) → GPU Compute-Saturated (`O2`)**:
  - **Before (`O0` PyTorch Eager, 8 samples @ 1 s)**: `GR3D_FREQ` stalled at **`42%–62%`** (mostly `53%–62%`, avg `VDD_GPU_SOC 9.35 W`), while a single ARM Cortex-A78AE core stayed pinned at **`78%–94%@2201 MHz`** (`VDD_CPU_CV 2.66 W`, `gpu@36.0–36.9 °C`, `RAM 6,819–6,822 / 62,828 MB`). Under `O0b` BF16 eager, `GR3D_FREQ` dropped even further to `31%–52%` (`VDD_GPU_SOC 6.09 W`).
  - **After (`O2` Hybrid TRT + Full CUDA Graph, 9 samples @ 500 ms)**: GPU utilization jumps to **`GR3D_FREQ 99%`** (fully compute-saturated), `VDD_GPU_SOC` rises to **`33.9–35.3 W`** (avg **`34.7 W`**), while `VDD_CPU_CV` drops **7x** (`2.66 W → 0.38 W`), `VIN_SYS_5V0 ~8.9 W` (~`44 W` combined rails vs `~6 W` idle), and thermals stay cool at **`gpu@40.7–41.8 °C`** (`cpu@40.4–41.2 °C`, `tj@40.8–41.8 °C`).
  - Unified Memory Note: Jetson uses unified LPDDR5 RAM (`RAM 8,840–8,841 / 62,828 MB` under `O2` vs `4,462 MB` idle); `torch.cuda.mem_get_info()` reflects OS page-cache fluctuations rather than isolated discrete VRAM, so engine footprint is reported via serialized `.plan` size (`665.89 MB`), PyTorch `peak_cuda_alloc_MB` (`1,115 MB`), and `tegrastats` system RAM.

### 4.4 Nsight Systems Before vs After (RTX 3090)
| Hardware Metric | Phase 0 Baseline | Phase 2 Verified Hybrid TRT + Graph |
|---|---|---|
| Steady-state launches per `B-rel` frame | ~13,000+ `cudaLaunchKernel` (62.6% of CUDA API time) | **1 `cudaGraphLaunch` / frame** |
| Non-TensorCore FP32 `ampere_sgemm` share | **47.1%** of total GPU kernel time | **0%** in Top 20 kernels |
| Top GPU kernels | `ampere_sgemm` + unfused `sin`/`cos`/`pow`/`rsqrt`/`copy` | Ampere `tensor16x8x16` BF16/FP16 XMMA, Myelin fused `_gemm_mha_v2`, fused RMSNorm & RoPE |
| Profiled E2E median (under `nsys`) | 763.25 ms (`StdDev 67.8 ms`) | **16.10 ms (`StdDev 0.15 ms`)** |
