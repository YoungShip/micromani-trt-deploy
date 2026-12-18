# MicroMani TensorRT 10.x & CUDA Edge Inference Optimization

> **Language**: [中文](./README.md) | **English**

High-performance **NVIDIA TensorRT 10.x + CUDA C++17 + CUDA Graph** edge deployment & profiling suite for precision robotic micro-manipulation models (**SmolVLA 403M 10-step Flow Matching VLA** + **ResNet-18 Local Visual Alignment Head `E`** + **Grasp Confirmation Classifier `C`**), verified cross-platform on both **RTX 3090 (Windows x64, SM 8.6, TRT 10.7)** and **Jetson AGX Orin 64 GB (Linux aarch64, SM 8.7, TRT 10.3, `MAXN`)**.

> **Evaluation Scope**: All latency, memory, power, and numerical accuracy measurements in this repository are **offline GPU inference benchmarks** on 50 held-out real validation frames (2,500 action steps for SmolVLA), strictly comparing TensorRT/CUDA outputs against the unmodified PyTorch reference baseline. Private checkpoints, lab datasets, and hardware control drivers are intentionally excluded.

---

## Highlights (Dual-Platform Verified)

### Workstation IPC — RTX 3090 (Windows x64, SM 8.6, TensorRT 10.7)

| Model | PyTorch Eager Baseline | Optimized Pipeline | P50 / P99 Latency | Speedup | VRAM / Engine | Numerical Parity (`val10` 50 frames) |
|---|---:|---|---:|---:|---:|---|
| **SmolVLA (`B-rel`, 403M)** | 511.07 / 587.27 ms (1.96 Hz) | **Hybrid TRT 10.7 (SigLIP FP16 + VLM FP16/BF16 FP32-RMSNorm + Expert BF16) + Full CUDA Graph** | **16.07 / 16.30 ms (62.2 Hz)** | **31.8x** | **776 MB** (-30.5%) / 667 MB `.plan` (**0.78 s** load vs 77.9 s) | `xyz` mean **28.7 μm**, P99 **0.177 mm**, max **0.421 mm** |
| **Alignment Head (`E`, ResNet-18+state)** | 4.579 / 6.802 ms | **Pure C++17 TRT 10.7 FP16 + Fused CUDA Kernel + CUDA Graph** | **0.292 / 0.424 ms (3,425 Hz)** | **15.7x** | 22.3 MB `.plan` / 2.2 MB dev (vs 61.6 MB) | mean **0.46 μm**, max **2.86 μm** |
| **Alignment Head (`E`, INT8 + FP32 Head)** | 4.579 ms | Pure C++17 TRT 10.7 INT8 PTQ (FP32 MLP head) + Fused CUDA + Graph | **0.231 / 0.364 ms (4,329 Hz)** | **19.8x** | 12.4 MB `.plan` / 0.6 MB dev | mean 13.0 μm, max 82.5 μm |
| **Confirm Head (`C`, ResNet-18 binary)** | 4.295 / 6.714 ms | **Pure C++17 TRT 10.7 FP16 + Fused CUDA Kernel + CUDA Graph** | **0.287 / 0.438 ms (3,484 Hz)** | **15.0x** | 22.1 MB `.plan` / 2.6 MB dev (vs 61.1 MB) | **50/50 (100%)** verdict match, max Δp 0.0093 |

### Embedded Edge SoC — Jetson AGX Orin 64 GB (Linux aarch64, SM 8.7, TensorRT 10.3, `MAXN`)

| Model | Orin Native Baseline | Optimized Pipeline | P50 / P99 Latency | Speedup (Same-HW) | Engine / `tegrastats` | Numerical Parity (`val10` 50 frames) |
|---|---:|---|---:|---:|---|---|
| **SmolVLA (`B-rel`, 403M)** | 548.05 / 556.93 ms (1.82 Hz) | **Hybrid TRT 10.3 + 418 FP32-RMSNorm + Full CUDA Graph** | **47.43 / 48.75 ms (21.1 Hz)** | **11.6x** *(12.9x vs BF16 eager)* | **665.9 MB** `.plan` (**0.58 s** vs 23.0 s load, **40.1x**), `GR3D ~55% → 99%`, `~41°C`, `~34.7 W` GPU+SoC | `xyz` mean **30.4 μm**, P99 **0.189 mm**, max **1.134 mm** |
| **Alignment Head (`E`, FP16)** | 6.458 / 6.972 ms | **Pure C++17 TRT 10.3 FP16 + Fused CUDA Kernel + CUDA Graph** | **1.008 / 1.066 ms (993 Hz)** | **6.41x** | 21.9 MB `.plan` / 2.25 MB dev (pre **27 μs**, 15.8x) | mean **0.47 μm**, max **3.69 μm** |
| **Alignment Head (`E`, INT8+FP32 Head)** | 6.458 ms | Pure C++17 TRT 10.3 INT8 PTQ (FP32 head) + Fused CUDA + Graph | **0.822 / 0.848 ms (1,216 Hz)** | **7.85x** | 11.5 MB `.plan` / 0.56 MB dev | mean 13.0 μm, max 82.4 μm |
| **Confirm Head (`C`, FP16)** | 6.106 / 6.943 ms | **Pure C++17 TRT 10.3 FP16 + Fused CUDA Kernel + CUDA Graph** | **0.992 / 1.042 ms (1,008 Hz)** | **6.15x** | 21.6 MB `.plan` / 2.25 MB dev (pre **26 μs**, 14.8x) | **50/50 (100%)** verdict match, max Δp 0.0068 |

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph P1["Phase 1: Pure C++17 Zero-Python Pipeline (E & C)"]
        A1["Raw RGB 480x640 uint8<br/>(Pinned Host Buffer)"] -->|"Async H2D"| A2["Fused CUDA Kernel (32x8)<br/>ROI Crop + FMA Norm + HWC→NCHW<br/>(31 μs 3090 / 27 μs Orin)"]
        A2 --> A3["TensorRT 10.x enqueueV3<br/>FP16 / INT8 PTQ (EntropyCalibrator2)"]
        A3 -->|"Full CUDA Graph (1 launch)"| A4["0.29 ms (3090, 15.7x)<br/>1.01 ms (Orin, 6.4x)<br/>0.46–0.47 μm err / 100% match"]
    end

    subgraph P2["Phase 2: Hybrid TensorRT 10.x SmolVLA Pipeline (B-rel)"]
        B1["2-Cam 480x640 uint8 + 4D State<br/>(Pinned Host + GPU Resize/Pad)"] --> B2["Engine 1: SigLIP Batched (B=2)<br/>TRT FP16 (189 MB)<br/>5.53 ms (3090) / 20.97 ms (Orin)"]
        B2 --> B3["Engine 2: VLM Prefix (135 tok, -23.7%)<br/>TRT FP16/BF16 + 418 FP32-RMSNorm<br/>(287 MB) + Odd-Layer KV Pre-Proj"]
        B3 -->|"Pre-Projected 16-Layer KV Cache"| B4["Engine 3: Action Expert (10 Flow Steps)<br/>TRT BF16 (190 MB)<br/>Cached RoPE / Masks / Timesteps"]
        B4 -->|"Full End-to-End CUDA Graph (1 launch)"| B5["RTX 3090: 16.07 ms (62.2 Hz, 31.8x)<br/>Jetson Orin: 47.43 ms (21.1 Hz, 11.6x, ~35W)<br/>0.58–0.78 s Load | 28.7–30.4 μm err"]
    end
```

---

## Key Engineering Findings & Case Studies

### 1. Nsight Systems Hardware Root-Cause Diagnosis (Phase 0)
Before touching any optimization, Nsight Systems (`nsys profile --trace=cuda,nvtx`) exposed two dominant hardware bottlenecks behind SmolVLA's **511.07 ms** baseline (of which 10-step Flow Matching denoising took **415.64 ms / 81.3%**):
1. **Extreme CPU/WDDM Kernel Launch Overhead**: **198,103 `cudaLaunchKernel` calls** (~13,000+ launches per frame), consuming **62.6%** of CUDA API time (`~20 μs` CPU dispatch overhead per tiny `2–8 μs` elementwise op). This is why simply switching PyTorch eager to BF16 (`A2`) did **not** speed up inference (`259 ms → 278 ms`) until CUDA Graph eliminated launch overhead (`278 ms → 34.7 ms`).
2. **Non-TensorCore FP32 `sgemm` Dominance**: Production inference inherited a training-time FP32 Action Expert guard, causing **47.1%** of total GPU kernel time to run in non-TensorCore FP32 `ampere_sgemm`.

After optimization (`T6-verified`), steady-state launches collapse to **1 `cudaGraphLaunch` per frame**, FP32 `ampere_sgemm` drops from **47.1% to 0%** in the Top 20 GPU kernels, and TensorRT Myelin fuses attention (`_gemm_mha_v2`), RMSNorm, and RoPE onto Ampere `tensor16x8x16` Tensor Cores. The exact same launch-bound pathology was independently verified on **Jetson AGX Orin (`tegrastats`)**: native PyTorch Eager (`548.05 ms`, `1.82 Hz`) pins a single ARM core at `78–94%` while starving the GPU at `GR3D ~55–60%` (`~9.4 W`); Hybrid TRT + Full CUDA Graph (`47.43 ms`, `21.1 Hz`, **`11.6x`**) saturates the GPU at **`GR3D 99%`** (`~34.7 W`) while cutting CPU power **7x** (`2.66 W → 0.38 W`).

### 2. Catching & Fixing FP16 `LlamaRMSNorm` Overflow in TensorRT 10.x
Combining per-subgraph optimal precisions (`SigLIP FP16` + `VLM Prefix FP16/BF16` + `Action Expert BF16`) initially achieved **16.09 ms (62.1 Hz)** and **776 MB VRAM** on RTX 3090 — **but** our 50-frame `val10` numerical parity gate immediately flagged a **1.59 mm mean / 10.41 mm max trajectory drift** (`T6-raw`).

- **Root Cause**: SmolVLA scales SigLIP image embeddings by `sqrt(960) ≈ 31.0` before entering the VLM text stack. Inside `LlamaRMSNorm` (`mean(x²) -> rsqrt`), squaring amplified activations in FP16 exceeds `65,504` (`half` max) and saturates/overflows.
- **Fix ([`scripts/bench_smolvla_trt_fp32norm.py`](scripts/bench_smolvla_trt_fp32norm.py))**: Inspecting the parsed TensorRT `INetworkDefinition`, we cast `ELEMENTWISE` / `UNARY` layers and pinned **418** `RMSNorm / Reduce / Pow / Sqrt / Div` layers to `trt.DataType.FLOAT` under `trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS` while keeping every GEMM/MatMul/Attention in FP16/BF16 Tensor Cores.
- **Cross-Platform Result**: Trajectory error dropped **55x** (`1.59 mm → 28.7 μm` mean on RTX 3090 / **`30.4 μm`** on Jetson AGX Orin TRT 10.3) with **zero latency penalty** (`16.09 ms → 16.07 ms`)!

### 3. Pure C++17 Zero-Python Pipeline & Cross-Platform FP16 vs. INT8 Trade-Off (`E` & `C`)
- **Fused CUDA Preprocess Kernel ([`cpp/preprocess_kernel.cu`](cpp/preprocess_kernel.cu))**: Replaces CPU ROI crop + 4 eager PyTorch GPU ops with a single `32×8` warp-coalesced CUDA kernel fusing ROI crop + precomputed FMA ImageNet normalization + `HWC → NCHW` in **31–35 μs** on RTX 3090 (**12.7x**) and **26–27 μs** on Jetson AGX Orin (**14.8–15.8x**).
- **Tail-Latency Elimination**: Capturing `H2D + fused kernel + TRT enqueueV3 + D2H` into a single CUDA Graph cuts `E` FP16 P99 latency by **3.5x** on Windows WDDM (`1.496 → 0.424 ms`) and **2.0x** on Jetson Linux (`2.117 → 1.066 ms`).
- **Consistent INT8 PTQ Trade-Off Across Both Platforms**: Custom `IInt8EntropyCalibrator2` (calibrated on 200 disjoint training frames) cuts model size to `11–12 MB` and latency to `0.23 ms` (3090) / `0.82 ms` (Orin). On safety-critical binary grasp confirmation `C`, INT8 reproduces the exact same 1/50 boundary flip (`49/50`) on both platforms vs FP16's **50/50 (100%)** match — making **FP16 + CUDA Graph** the recommended operating point on both RTX 3090 and Jetson AGX Orin.

---

## Progressive SmolVLA Ablation (`val10`, 50 Frames = 2,500 Action Steps)

| Platform & Stage / Configuration | Cold Load | VRAM / `.plan` | P50 | P99 | FPS | Speedup | `xyz` Mean / Max Err |
|---|---:|---:|---:|---:|---:|---:|---:|
| **RTX 3090 — P0: PyTorch Eager Baseline** | 77.94 s | 1,116 MB | 511.07 ms | 587.27 ms | 1.96 Hz | 1.0x | Ref |
| RTX 3090 — A1: PyTorch Opt FP32 Eager (135-tok, Odd-KV, SDPA) | — | 1,139 MB | 259.27 ms | 291.95 ms | 3.9 Hz | 2.0x | 24.6 μm / 0.482 mm |
| RTX 3090 — A2: PyTorch Opt BF16 Eager (launch-bound proof) | — | 952 MB | 278.33 ms | 295.28 ms | 3.6 Hz | 1.8x | 24.0 μm / 0.500 mm |
| RTX 3090 — A3: PyTorch Opt BF16 + Full CUDA Graph | — | 961 MB | 34.70 ms | 35.23 ms | 28.8 Hz | 14.7x | 24.0 μm / 0.500 mm |
| RTX 3090 — A4: PyTorch Opt FP16 + Full CUDA Graph | — | 972 MB | 33.71 ms | 33.83 ms | 29.7 Hz | 15.2x | 22.3 μm / 0.485 mm |
| RTX 3090 — T1: Pure TRT 10.7 BF16 (Stream) | 1.12 s | 1,516 MB | 42.98 ms | 47.29 ms | 23.3 Hz | 11.9x | 27.0 μm / 0.408 mm |
| RTX 3090 — T2: Pure TRT 10.7 BF16 + Full CUDA Graph | 1.11 s | 1,480 MB | 31.75 ms | 32.17 ms | 31.5 Hz | 16.1x | 27.0 μm / 0.408 mm |
| RTX 3090 — T4: Pure TRT 10.7 FP16 + Full CUDA Graph | 1.07 s | 1,248 MB | 23.42 ms | 23.58 ms | 42.7 Hz | 21.8x | 26.8 μm / 0.375 mm |
| *RTX 3090 — T6-raw: Hybrid TRT (unconstrained FP16 RMSNorm — FAIL)* | 0.79 s | 776 MB | 16.09 ms | 16.24 ms | 62.1 Hz | 31.8x | *1.594 mm / 10.410 mm* |
| **RTX 3090 — T6-verified: Hybrid TRT + FP32-RMSNorm + Full Graph** | **0.78 s** | **776 MB** | **16.07 ms** | **16.30 ms** | **62.2 Hz** | **31.8x** | **28.7 μm / 0.421 mm** |
| **Jetson Orin — O0: Native PyTorch Eager Baseline (Prod)** | 23.04 s | 1,115 MB alloc | 548.05 ms | 556.93 ms | 1.82 Hz | 1.0x | 22.0 μm / 0.701 mm *(vs 3090)* |
| Jetson Orin — O0b: Native PyTorch BF16 Eager (launch-bound) | 22.09 s | 925 MB alloc | 613.67 ms | 635.56 ms | 1.63 Hz | 0.89x | 21.9 μm / 0.702 mm *(vs 3090)* |
| Jetson Orin — O1: Hybrid TRT 10.3 + FP32-RMSNorm (Stream) | 0.66 s | 666 MB `.plan` | 53.86 ms | 54.33 ms | 18.6 Hz | 10.2x | 30.4 μm / 1.134 mm |
| **Jetson Orin — O2: Hybrid TRT 10.3 + FP32-RMSNorm + Full Graph** | **0.58 s** | **666 MB `.plan`** | **47.43 ms** | **48.75 ms** | **21.1 Hz** | **11.6x** | **30.4 μm / 1.134 mm** |

Full tables and raw JSON measurements for both platforms are available in [`benchmarks/REPORT.md`](benchmarks/REPORT.md) and [`benchmarks/`](benchmarks/).

---

## Repository Structure

```text
micromani-trt-deploy/
├── cpp/                                   # Phase 1: Pure C++17 TensorRT 10.x + Fused CUDA Kernel
│   ├── CMakeLists.txt                     # Parameterized TRT_ROOT & CUDA arch (SM 8.6 3090 / SM 8.7 Orin)
│   ├── preprocess_kernel.cuh / .cu        # 32x8 warp-coalesced fused ROI + FMA norm + HWC->NCHW kernel
│   ├── int8_calibrator.hpp                # Custom IInt8EntropyCalibrator2 reusing the fused CUDA kernel
│   ├── trt_engine.hpp                     # TRT 10.x IBuilder/IRuntime/enqueueV3 + Pinned Memory + CUDA Graph
│   └── main.cpp                           # Standalone C++17 accuracy & latency benchmark runner
├── scripts/                               # Phase 0 & Phase 2: Profiling, ONNX Export & Hybrid TRT 10.x
│   ├── _env.py                            # Shared CLI/env path & TensorRT/CUDA library registration
│   ├── profile_phase0.py                  # PyTorch baseline profiling & NVTX instrumentation
│   ├── export_ec_onnx.py                  # E/C static ONNX export, ORT CUDA EP check & C++ binary packer
│   ├── bench_smolvla_pytorch_opt.py       # Progressive PyTorch ablations (A1-A4)
│   ├── export_smolvla_trt.py              # 3-subgraph ONNX export + TRT BF16/FP16 builder + constants export
│   ├── bench_smolvla_trt.py               # Pure TRT 10.x BF16/FP16 Stream & CUDA Graph benchmark
│   ├── bench_smolvla_trt_hybrid.py        # Hybrid mixed-precision TRT runner
│   ├── bench_smolvla_trt_fp32norm.py      # FP32-RMSNorm precision constraint fix + verified benchmark
│   ├── bench_orin_ec_pytorch.py           # Jetson Orin native PyTorch E/C baseline (zero torchvision dep)
│   ├── bench_orin_smolvla_pytorch.py      # Jetson Orin native PyTorch SmolVLA baseline + tegrastats
│   └── bench_orin_smolvla_trt.py          # Jetson Orin SM 8.7 TRT 10.3 SmolVLA builder + tegrastats bench
└── benchmarks/                            # Verified Dual-Platform (RTX 3090 + Jetson Orin) Report & JSONs
    ├── REPORT.md
    ├── phase1_cpp_ec.json
    ├── phase2_pytorch_opt.json
    ├── phase2_trt_build.json
    ├── phase2_trt_smolvla.json
    ├── phase2_trt_hybrid.json
    ├── phase2_trt_hybrid_verified.json
    ├── orin_phase0_ec_pytorch.json
    ├── orin_phase0_smolvla_pytorch.json
    ├── orin_phase1_cpp_ec.json
    └── orin_phase2_trt_smolvla.json
```

---

## Quick Start (Bring Your Own Checkpoints & Validation Pack)

### 1. Prerequisites
- NVIDIA GPU: Ampere SM 8.6+ workstation GPU (e.g., RTX 3090) or **Jetson AGX Orin** (SM 8.7, JetPack 6 / L4T R36)
- CUDA Toolkit 12.x + **TensorRT 10.x SDK** (`10.7` on Windows/Linux x64, `10.3` via JetPack on Jetson Orin)
- CMake ≥ 3.22, Ninja / Make, C++17 compiler (MSVC 2022 or GCC ≥ 11)
- Python ≥ 3.10 with `pip install -r requirements.txt`

### 2. Build & Run Pure C++17 `E` / `C` Benchmark (Phase 1)
```bash
# Export ONNX & pack binary datasets from your checkpoints (on workstation)
python scripts/export_ec_onnx.py \
  --ckpt-e /path/to/eye_img_state.pt \
  --ckpt-c /path/to/confirm_full.pt \
  --plr-check /path/to/plr_check.npz \
  --artifacts-dir ./artifacts

# Build C++17 + CUDA executable (RTX 3090 SM 8.6)
cmake -S cpp -B cpp/build -G Ninja \
  -DTRT_ROOT="$TRT_ROOT" \
  -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build cpp/build

# Or build natively on Jetson AGX Orin (Linux aarch64, SM 8.7, system TensorRT under /usr)
cmake -S cpp -B cpp/build \
  -DTRT_ROOT=/usr \
  -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build cpp/build -j$(nproc)

# Run FP32 / FP16 / INT8 PTQ + CUDA Graph benchmark
./cpp/build/ec_trt_bench --artifacts-dir ./artifacts --output ./benchmarks/phase1_cpp_ec.json
```

### 3. Export & Benchmark Verified Hybrid TensorRT 10.x SmolVLA (Phase 2)
```bash
# Step A (Workstation): Export 3 static ONNX subgraphs + zero-weight runtime constants + engines
python scripts/export_smolvla_trt.py \
  --ckpt-brel /path/to/smolvla/pretrained_model \
  --artifacts-dir ./artifacts \
  --benchmarks-dir ./benchmarks

# Step B (Workstation RTX 3090): Build FP32-RMSNorm constrained VLM & run verified benchmark
python scripts/bench_smolvla_trt_fp32norm.py \
  --mode bench \
  --artifacts-dir ./artifacts \
  --benchmarks-dir ./benchmarks

# Step C (Jetson AGX Orin): Measure native PyTorch baselines, build SM 8.7 TRT 10.3 engines & benchmark with tegrastats
python3 scripts/bench_orin_ec_pytorch.py --artifacts-dir ./artifacts --benchmarks-dir ./benchmarks
python3 scripts/bench_orin_smolvla_pytorch.py --ckpt-dir /path/to/smolvla/pretrained_model --vlm-dir /path/to/SmolVLM2-500M --artifacts-dir ./artifacts --benchmarks-dir ./benchmarks
python3 scripts/bench_orin_smolvla_trt.py --artifacts-dir ./artifacts --benchmarks-dir ./benchmarks

# Optional: Capture Nsight Systems timeline
nsys profile --trace=cuda,nvtx -o phase2_trt_optimized \
  python scripts/bench_smolvla_trt_fp32norm.py --mode nsys --artifacts-dir ./artifacts
```

---

## License

Released under the [MIT License](LICENSE).
