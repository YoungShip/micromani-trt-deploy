# MicroMani TensorRT 10.7 & CUDA Edge Inference Optimization

High-performance **NVIDIA TensorRT 10.7 + CUDA C++17 + CUDA Graph** edge deployment & profiling suite for precision robotic micro-manipulation models (**SmolVLA 403M 10-step Flow Matching VLA** + **ResNet-18 Local Visual Alignment Head `E`** + **Grasp Confirmation Classifier `C`**), verified on an **RTX 3090 (Ampere SM 8.6)**.

> **Evaluation Scope**: All latency, memory, and numerical accuracy measurements in this repository are **offline GPU inference benchmarks** on 50 held-out real validation frames (2,500 action steps for SmolVLA), strictly comparing TensorRT/CUDA outputs against the unmodified PyTorch reference baseline. Private checkpoints, lab datasets, and hardware control drivers are intentionally excluded.

---

## Highlights (Verified on RTX 3090)

| Model | PyTorch Eager Baseline | Optimized Pipeline | P50 / P99 Latency | Speedup | VRAM / Engine | Numerical Parity (`val10` 50 frames) |
|---|---:|---|---:|---:|---:|---|
| **SmolVLA (`B-rel`, 403M)** | 511.07 / 587.27 ms (1.96 Hz) | **Hybrid TRT 10.7 (SigLIP FP16 + VLM FP16/BF16 FP32-RMSNorm + Expert BF16) + Full CUDA Graph** | **16.07 / 16.30 ms (62.2 Hz)** | **31.8x** | **776 MB** (-30.5%) / 667 MB `.plan` (**0.78 s** load vs 77.9 s) | `xyz` mean **28.7 μm**, P99 **0.177 mm**, max **0.421 mm** |
| **Alignment Head (`E`, ResNet-18+state)** | 4.579 / 6.802 ms | **Pure C++17 TRT 10.7 FP16 + Fused CUDA Kernel + CUDA Graph** | **0.292 / 0.424 ms (3,425 Hz)** | **15.7x** | 22.3 MB `.plan` / 2.2 MB dev (vs 61.6 MB) | mean **0.46 μm**, max **2.86 μm** |
| **Alignment Head (`E`, INT8 + FP32 Head)** | 4.579 ms | Pure C++17 TRT 10.7 INT8 PTQ (FP32 MLP head) + Fused CUDA + Graph | **0.231 / 0.364 ms (4,329 Hz)** | **19.8x** | 12.4 MB `.plan` / 0.6 MB dev | mean 13.0 μm, max 82.5 μm |
| **Confirm Head (`C`, ResNet-18 binary)** | 4.295 / 6.714 ms | **Pure C++17 TRT 10.7 FP16 + Fused CUDA Kernel + CUDA Graph** | **0.287 / 0.438 ms (3,484 Hz)** | **15.0x** | 22.1 MB `.plan` / 2.6 MB dev (vs 61.1 MB) | **50/50 (100%)** verdict match, max Δp 0.0093 |

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph P1["Phase 1: Pure C++17 Zero-Python Pipeline (E & C)"]
        A1["Raw RGB 480x640 uint8<br/>(Pinned Host Buffer)"] -->|"Async H2D"| A2["Fused CUDA Kernel (32x8)<br/>ROI Crop + FMA Norm + HWC→NCHW<br/>(31–35 μs, 12.7x vs PyTorch)"]
        A2 --> A3["TensorRT 10.7 enqueueV3<br/>FP16 / INT8 PTQ (EntropyCalibrator2)"]
        A3 -->|"Full CUDA Graph (1 launch)"| A4["0.29 ms P50 (15x)<br/>0.46 μm mean err / 100% match"]
    end

    subgraph P2["Phase 2: Hybrid TensorRT 10.7 SmolVLA Pipeline (B-rel)"]
        B1["2-Cam 480x640 uint8 + 4D State<br/>(Pinned Host + GPU Resize/Pad)"] --> B2["Engine 1: SigLIP Batched (B=2)<br/>TRT FP16 (189 MB, 5.53 ms)<br/>Static 512x512 PosEmb"]
        B2 --> B3["Engine 2: VLM Prefix (135 tok, -23.7%)<br/>TRT FP16/BF16 + 418 FP32-RMSNorm<br/>(287 MB, 2.17 ms) + Odd-Layer KV Pre-Proj"]
        B3 -->|"Pre-Projected 16-Layer KV Cache"| B4["Engine 3: Action Expert (10 Flow Steps)<br/>TRT BF16 (190 MB, 17.95 ms stream)<br/>Cached RoPE / Masks / Timesteps"]
        B4 -->|"Full End-to-End CUDA Graph (1 launch)"| B5["16.07 ms P50 / 16.30 ms P99 (62.2 Hz, 31.8x)<br/>776 MB VRAM | 0.78 s Cold Load | 28.7 μm err"]
    end
```

---

## Key Engineering Findings & Case Studies

### 1. Nsight Systems Hardware Root-Cause Diagnosis (Phase 0)
Before touching any optimization, Nsight Systems (`nsys profile --trace=cuda,nvtx`) exposed two dominant hardware bottlenecks behind SmolVLA's **511.07 ms** baseline (of which 10-step Flow Matching denoising took **415.64 ms / 81.3%**):
1. **Extreme CPU/WDDM Kernel Launch Overhead**: **198,103 `cudaLaunchKernel` calls** (~13,000+ launches per frame), consuming **62.6%** of CUDA API time (`~20 μs` CPU dispatch overhead per tiny `2–8 μs` elementwise op). This is why simply switching PyTorch eager to BF16 (`A2`) did **not** speed up inference (`259 ms → 278 ms`) until CUDA Graph eliminated launch overhead (`278 ms → 34.7 ms`).
2. **Non-TensorCore FP32 `sgemm` Dominance**: Production inference inherited a training-time FP32 Action Expert guard, causing **47.1%** of total GPU kernel time to run in non-TensorCore FP32 `ampere_sgemm`.

After optimization (`T6-verified`), steady-state launches collapse to **1 `cudaGraphLaunch` per frame**, FP32 `ampere_sgemm` drops from **47.1% to 0%** in the Top 20 GPU kernels, and TensorRT Myelin fuses attention (`_gemm_mha_v2`), RMSNorm, and RoPE onto Ampere `tensor16x8x16` Tensor Cores.

### 2. Catching & Fixing FP16 `LlamaRMSNorm` Overflow in TensorRT 10.7
Combining per-subgraph optimal precisions (`SigLIP FP16` + `VLM Prefix FP16/BF16` + `Action Expert BF16`) initially achieved **16.09 ms (62.1 Hz)** and **776 MB VRAM** — **but** our 50-frame `val10` numerical parity gate immediately flagged a **1.59 mm mean / 10.41 mm max trajectory drift** (`T6-raw`).

- **Root Cause**: SmolVLA scales SigLIP image embeddings by `sqrt(960) ≈ 31.0` before entering the VLM text stack. Inside `LlamaRMSNorm` (`mean(x²) -> rsqrt`), squaring amplified activations in FP16 exceeds `65,504` (`half` max) and saturates/overflows.
- **Fix ([`scripts/bench_smolvla_trt_fp32norm.py`](scripts/bench_smolvla_trt_fp32norm.py))**: Inspecting the parsed TensorRT `INetworkDefinition`, we cast `ELEMENTWISE` / `UNARY` layers and pinned **418 / 3,868** `RMSNorm / Reduce / Pow / Sqrt / Div` layers to `trt.DataType.FLOAT` under `trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS` while keeping every GEMM/MatMul/Attention in FP16/BF16 Tensor Cores.
- **Result**: Trajectory error dropped **55x** (`1.59 mm → 28.7 μm` mean, `10.41 mm → 0.421 mm` max) with **zero latency penalty** (`16.09 ms → 16.07 ms`)!

### 3. Pure C++17 Zero-Python Pipeline & FP16 vs. INT8 Trade-Off (`E` & `C`)
- **Fused CUDA Preprocess Kernel ([`cpp/preprocess_kernel.cu`](cpp/preprocess_kernel.cu))**: Replaces CPU ROI crop + 4 eager PyTorch GPU ops (`393 μs`) with a single `32×8` warp-coalesced CUDA kernel fusing ROI crop + precomputed FMA ImageNet normalization + `HWC → NCHW` in **31–35 μs** (**12.7x**).
- **WDDM Tail-Latency Elimination**: Capturing `H2D + fused kernel + TRT enqueueV3 + D2H` into a single CUDA Graph reduces `E` FP16 P99 latency by **3.5x** (`1.496 ms → 0.424 ms`).
- **INT8 PTQ Engineering Decision**: Custom `IInt8EntropyCalibrator2` (calibrated on 200 disjoint training frames) cuts model size to `12 MB` and latency to `0.23 ms` (~20x). Pinning `E`'s regression MLP head to FP32 cuts INT8 max drift by 14% (`96.0 → 82.5 μm`), while on safety-critical binary grasp confirmation `C`, INT8 flips 1/50 boundary verdicts (`49/50`) vs FP16's **50/50 (100%)** match at `0.287 ms` — making **FP16 + CUDA Graph** the recommended RTX 3090 operating point.

---

## Progressive SmolVLA Ablation (`val10`, 50 Frames = 2,500 Action Steps)

| Stage / Configuration | Cold Load | VRAM | P50 | P99 | FPS | Speedup | `xyz` Mean / Max Err |
|---|---:|---:|---:|---:|---:|---:|---:|
| **P0: PyTorch Eager Baseline** | 77.94 s | 1,116 MB | 511.07 ms | 587.27 ms | 1.96 Hz | 1.0x | Ref |
| A1: PyTorch Opt FP32 Eager (135-tok, Odd-KV, SDPA) | — | 1,139 MB | 259.27 ms | 291.95 ms | 3.9 Hz | 2.0x | 24.6 μm / 0.482 mm |
| A2: PyTorch Opt BF16 Eager (launch-bound proof) | — | 952 MB | 278.33 ms | 295.28 ms | 3.6 Hz | 1.8x | 24.0 μm / 0.500 mm |
| A3: PyTorch Opt BF16 + Full CUDA Graph | — | 961 MB | 34.70 ms | 35.23 ms | 28.8 Hz | 14.7x | 24.0 μm / 0.500 mm |
| A4: PyTorch Opt FP16 + Full CUDA Graph | — | 972 MB | 33.71 ms | 33.83 ms | 29.7 Hz | 15.2x | 22.3 μm / 0.485 mm |
| T1: Pure TRT 10.7 BF16 (Stream) | 1.12 s | 1,516 MB | 42.98 ms | 47.29 ms | 23.3 Hz | 11.9x | 27.0 μm / 0.408 mm |
| T2: Pure TRT 10.7 BF16 + Full CUDA Graph | 1.11 s | 1,480 MB | 31.75 ms | 32.17 ms | 31.5 Hz | 16.1x | 27.0 μm / 0.408 mm |
| T4: Pure TRT 10.7 FP16 + Full CUDA Graph | 1.07 s | 1,248 MB | 23.42 ms | 23.58 ms | 42.7 Hz | 21.8x | 26.8 μm / 0.375 mm |
| *T6-raw: Hybrid TRT (unconstrained FP16 RMSNorm — FAIL)* | 0.79 s | 776 MB | 16.09 ms | 16.24 ms | 62.1 Hz | 31.8x | *1.594 mm / 10.410 mm* |
| **T6-verified: Hybrid TRT + FP32-RMSNorm + Full Graph** | **0.78 s** | **776 MB** | **16.07 ms** | **16.30 ms** | **62.2 Hz** | **31.8x** | **28.7 μm / 0.421 mm** |

Full tables and raw JSON measurements are available in [`benchmarks/REPORT.md`](benchmarks/REPORT.md) and [`benchmarks/`](benchmarks/).

---

## Repository Structure

```text
micromani-trt-deploy/
├── cpp/                                   # Phase 1: Pure C++17 TensorRT 10.7 + Fused CUDA Kernel
│   ├── CMakeLists.txt                     # Parameterized TRT_ROOT & CUDA architecture (Windows/Linux)
│   ├── preprocess_kernel.cuh / .cu        # 32x8 warp-coalesced fused ROI + FMA norm + HWC->NCHW kernel
│   ├── int8_calibrator.hpp                # Custom IInt8EntropyCalibrator2 reusing the fused CUDA kernel
│   ├── trt_engine.hpp                     # TRT 10.7 IBuilder/IRuntime/enqueueV3 + Pinned Memory + CUDA Graph
│   └── main.cpp                           # Standalone C++17 accuracy & latency benchmark runner
├── scripts/                               # Phase 0 & Phase 2: Profiling, ONNX Export & Hybrid TRT 10.7
│   ├── _env.py                            # Shared CLI/env path & TensorRT/CUDA library registration
│   ├── profile_phase0.py                  # PyTorch baseline profiling & NVTX instrumentation
│   ├── export_ec_onnx.py                  # E/C static ONNX export, ORT CUDA EP check & C++ binary packer
│   ├── bench_smolvla_pytorch_opt.py       # Progressive PyTorch ablations (A1-A4)
│   ├── export_smolvla_trt.py              # 3-subgraph ONNX export + TRT BF16/FP16 builder + constants export
│   ├── bench_smolvla_trt.py               # Pure TRT 10.7 BF16/FP16 Stream & CUDA Graph benchmark
│   ├── bench_smolvla_trt_hybrid.py        # Hybrid mixed-precision TRT runner
│   └── bench_smolvla_trt_fp32norm.py      # FP32-RMSNorm precision constraint fix + verified benchmark
└── benchmarks/                            # Verified RTX 3090 offline benchmark report & JSON logs
    ├── REPORT.md
    ├── phase1_cpp_ec.json
    ├── phase2_pytorch_opt.json
    ├── phase2_trt_build.json
    ├── phase2_trt_smolvla.json
    ├── phase2_trt_hybrid.json
    └── phase2_trt_hybrid_verified.json
```

---

## Quick Start (Bring Your Own Checkpoints & Validation Pack)

### 1. Prerequisites
- NVIDIA GPU (Ampere SM 8.6 or newer recommended for native BF16/FP16 Tensor Cores)
- CUDA Toolkit 12.x + **TensorRT 10.7 SDK** (set `TRT_ROOT=/path/to/TensorRT-10.7.x`)
- CMake ≥ 3.24, Ninja / Make, C++17 compiler (MSVC 2022 or GCC ≥ 11)
- Python ≥ 3.10 with `pip install -r requirements.txt`

### 2. Build & Run Pure C++17 `E` / `C` Benchmark (Phase 1)
```bash
# Export ONNX & pack binary datasets from your checkpoints
python scripts/export_ec_onnx.py \
  --ckpt-e /path/to/eye_img_state.pt \
  --ckpt-c /path/to/confirm_full.pt \
  --plr-check /path/to/plr_check.npz \
  --artifacts-dir ./artifacts

# Build C++17 + CUDA executable
cmake -S cpp -B cpp/build -G Ninja \
  -DTRT_ROOT="$TRT_ROOT" \
  -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build cpp/build

# Run FP32 / FP16 / INT8 PTQ + CUDA Graph benchmark
./cpp/build/ec_trt_bench --artifacts-dir ./artifacts --output ./benchmarks/phase1_cpp_ec.json
```

### 3. Export & Benchmark Verified Hybrid TensorRT 10.7 SmolVLA (Phase 2)
```bash
# Step A: Export 3 static ONNX subgraphs + zero-weight runtime constants + BF16/FP16 engines
python scripts/export_smolvla_trt.py \
  --ckpt-brel /path/to/smolvla/pretrained_model \
  --artifacts-dir ./artifacts \
  --benchmarks-dir ./benchmarks

# Step B: Build FP32-RMSNorm constrained VLM engine & run verified Hybrid TRT + CUDA Graph benchmark
python scripts/bench_smolvla_trt_fp32norm.py \
  --mode bench \
  --artifacts-dir ./artifacts \
  --benchmarks-dir ./benchmarks

# Optional: Capture Nsight Systems timeline
nsys profile --trace=cuda,nvtx -o phase2_trt_optimized \
  python scripts/bench_smolvla_trt_fp32norm.py --mode nsys --artifacts-dir ./artifacts
```

---

## License

Released under the [MIT License](LICENSE).
