# MicroMani TensorRT 10.x & CUDA 跨平台端侧推理加速

> **语言**：**中文** | [English](./README_EN.md)

面向微器件精密操作机器人模型（**SmolVLA 403M 10 步 Flow Matching VLA** + **ResNet-18 局部视觉对准头 `E`** + **纯视觉夹持确认二分类头 `C`**）的 **NVIDIA TensorRT 10.x + 纯 C++17 / CUDA + CUDA Graph** 跨平台推理优化与性能剖析工程，已在 **RTX 3090（Windows x64，SM 8.6，TensorRT 10.7）** 与 **Jetson AGX Orin 64 GB（Linux aarch64，SM 8.7，TensorRT 10.3，`MAXN`）** 完成双平台同硬件实测验证。

> **评测边界说明**：本仓库所有时延、显存/内存、功耗与数值精度数据均为 **50 帧真实留出验证观测（`val10`，对应 SmolVLA 2,500 步动作预测）的离线 GPU 推理基准**，严格对照未修改的同平台原生 PyTorch 基线，不涉及实机机械臂驱动；私有模型权重、实验数据集及硬件控制代码均已脱敏排除。

---

## 核心实测结果（双平台同硬件对照）

### 1. 工控机平台 — RTX 3090（Windows x64，SM 8.6，TensorRT 10.7）

| 模型 | PyTorch 原生基线 | 优化实现 | P50 / P99 时延 | 同硬件加速比 | 显存 / 引擎体积 | 数值精度对齐（`val10` 50 帧） |
|---|---:|---|---:|---:|---:|---|
| **SmolVLA（`B-rel`，403M）** | 511.07 / 587.27 ms（1.96 Hz） | **混合精度 TRT 10.7（SigLIP FP16 + VLM FP16/BF16 锁 418 层 FP32-RMSNorm + Expert BF16）+ 全链路 CUDA Graph** | **16.07 / 16.30 ms（62.2 Hz）** | **31.8x** | **776 MB**（-30.5%）/ 667 MB `.plan`（冷启动 **0.78 s** vs 77.9 s） | `xyz` 均值 **28.7 μm**，P99 **0.177 mm**，最大 **0.421 mm** |
| **对准头（`E`，ResNet-18+状态）** | 4.579 / 6.802 ms | **纯 C++17 TRT 10.7 FP16 + 融合 CUDA 核 + CUDA Graph** | **0.292 / 0.424 ms（3,425 Hz）** | **15.7x** | 22.3 MB `.plan` / 2.2 MB 设备显存（vs 61.6 MB） | 均值 **0.46 μm**，最大 **2.86 μm** |
| **对准头（`E`，INT8 + FP32 回归头）** | 4.579 ms | 纯 C++17 TRT 10.7 INT8 PTQ（保留 FP32 头）+ 融合核 + Graph | **0.231 / 0.364 ms（4,329 Hz）** | **19.8x** | 12.4 MB `.plan` / 0.6 MB 设备显存 | 均值 13.0 μm，最大 82.5 μm |
| **确认头（`C`，ResNet-18 二分类）** | 4.295 / 6.714 ms | **纯 C++17 TRT 10.7 FP16 + 融合 CUDA 核 + CUDA Graph** | **0.287 / 0.438 ms（3,484 Hz）** | **15.0x** | 22.1 MB `.plan` / 2.6 MB 设备显存（vs 61.1 MB） | **50/50（100%）** 决策一致，最大 Δp 0.0093 |

### 2. 嵌入式端侧 — Jetson AGX Orin 64 GB（Linux aarch64，SM 8.7，TensorRT 10.3，`MAXN`）

| 模型 | Orin 原生 PyTorch 基线 | 优化实现 | P50 / P99 时延 | 同硬件加速比 | 引擎 / `tegrastats` 遥测 | 数值精度对齐（`val10` 50 帧） |
|---|---:|---|---:|---:|---|---|
| **SmolVLA（`B-rel`，403M）** | 548.05 / 556.93 ms（1.82 Hz） | **混合精度 TRT 10.3 + 418 FP32-RMSNorm + 全链路 CUDA Graph** | **47.43 / 48.75 ms（21.1 Hz）** | **11.6x**（vs BF16 eager `12.9x`） | **665.9 MB** `.plan`（冷启动 **0.58 s** vs 23.0 s，**40.1x**），`GR3D ~55% → 99%`，`~41°C`，`~34.7 W` GPU+SoC | `xyz` 均值 **30.4 μm**，P99 **0.189 mm**，最大 **1.134 mm** |
| **对准头（`E`，FP16）** | 6.458 / 6.972 ms | **纯 C++17 TRT 10.3 FP16 + 融合 CUDA 核 + CUDA Graph** | **1.008 / 1.066 ms（993 Hz）** | **6.41x** | 21.9 MB `.plan` / 2.25 MB dev（预处理 **27 μs**，15.8x） | 均值 **0.47 μm**，最大 **3.69 μm** |
| **对准头（`E`，INT8 + FP32 回归头）** | 6.458 ms | 纯 C++17 TRT 10.3 INT8 PTQ（FP32 头）+ 融合核 + Graph | **0.822 / 0.848 ms（1,216 Hz）** | **7.85x** | 11.5 MB `.plan` / 0.56 MB dev | 均值 13.0 μm，最大 82.4 μm |
| **确认头（`C`，FP16）** | 6.106 / 6.943 ms | **纯 C++17 TRT 10.3 FP16 + 融合 CUDA 核 + CUDA Graph** | **0.992 / 1.042 ms（1,008 Hz）** | **6.15x** | 21.6 MB `.plan` / 2.25 MB dev（预处理 **26 μs**，14.8x） | **50/50（100%）** 决策一致，最大 Δp 0.0068 |

---

## 系统架构总览

```mermaid
flowchart LR
    subgraph P1["阶段一：纯 C++17 零 Python 管线（E & C）"]
        A1["原始 RGB 480x640 uint8<br/>(Pinned 锁页内存)"] -->|"异步 H2D"| A2["融合 CUDA 核 (32x8)<br/>ROI 裁剪 + FMA 归一化 + HWC→NCHW<br/>(31 μs 3090 / 27 μs Orin)"]
        A2 --> A3["TensorRT 10.x enqueueV3<br/>FP16 / INT8 PTQ (EntropyCalibrator2)"]
        A3 -->|"全链路 CUDA Graph (单次启动)"| A4["0.29 ms (3090, 15.7x)<br/>1.01 ms (Orin, 6.4x)<br/>0.46–0.47 μm 误差 / 100% 一致"]
    end

    subgraph P2["阶段二：SmolVLA 混合精度 TensorRT 10.x 管线（B-rel）"]
        B1["双目 480x640 uint8 + 4D 状态<br/>(锁页内存 + GPU Resize/Pad)"] --> B2["引擎 1：SigLIP 双目批推理 (B=2)<br/>TRT FP16 (189 MB)<br/>5.53 ms (3090) / 20.97 ms (Orin)"]
        B2 --> B3["引擎 2：VLM Prefix (135 tok, -23.7%)<br/>TRT FP16/BF16 + 418 FP32-RMSNorm<br/>(287 MB) + 奇数层 KV 预投影前移"]
        B3 -->|"预投影 16 层 KV Cache"| B4["引擎 3：Action Expert (10 步去噪)<br/>TRT BF16 (190 MB)<br/>静态缓存 RoPE / Mask / 时间步"]
        B4 -->|"全链路 CUDA Graph (单次启动)"| B5["RTX 3090：16.07 ms (62.2 Hz, 31.8x)<br/>Jetson Orin：47.43 ms (21.1 Hz, 11.6x, ~35W)<br/>0.58–0.78 s 冷启动 | 28.7–30.4 μm 误差"]
    end
```

---

## 核心工程发现与排错案例

### 1. Nsight Systems 硬件级瓶颈定位（Phase 0）
在动手优化前，通过 `nsys profile --trace=cuda,nvtx` 定位出 SmolVLA **511.07 ms** 基线（其中 10 步 Flow Matching 去噪独占 **415.64 ms / 81.3%**）背后的两大硬件根因：
1. **极端 CPU/WDDM Kernel 启动瓶颈**：短采样窗口内 `cudaLaunchKernel` 被调用 **198,103 次**（单帧 ~13,000+ 次启动），占 CUDA API 总耗时的 **62.6%**（单次 CPU 派发约 `20 μs` 远超 `2–8 μs` 细碎算子本身）。这也解释了为何 Eager 模式下单纯切 BF16（`A2`）反而**变慢**（`259 → 278 ms`），直到 CUDA Graph 消除启动开销后才骤降至 `34.7 ms`。
2. **非 TensorCore 的 FP32 `sgemm` 占比过高**：生产推理沿用了训练期防下溢的 FP32 Action Expert 配置，导致 **47.1%** 的 GPU Kernel 时间耗费在非 TensorCore FP32 `ampere_sgemm` 上。

优化后（`T6-verified`），稳态调用坍缩为 **1 次/帧 `cudaGraphLaunch`**，Top 20 Kernel 中 FP32 `ampere_sgemm` 降至 **0%**，全面由 Ampere `tensor16x8x16` TensorCore 与 TensorRT Myelin 融合算子（`_gemm_mha_v2` / RMSNorm / RoPE）接管。同一瓶颈也在 **Jetson AGX Orin（`tegrastats`）** 上独立复现：原生 PyTorch 基线（`548.05 ms`，`1.82 Hz`）下单颗 ARM 核飙至 `78–94%`，GPU 饥饿在 `GR3D ~55–60%`（`~9.4 W`）；混合精度 TRT + CUDA Graph（`47.43 ms`，`21.1 Hz`，**`11.6x`**）将 GPU 打满至 **`GR3D 99%`**（`~34.7 W`），同时 CPU 功耗降低 **7x**（`2.66 → 0.38 W`）。

### 2. 定位并修复 TensorRT 10.x 中 FP16 `LlamaRMSNorm` 数值溢出
将三段子图分别切至最优精度（`SigLIP FP16` + `VLM Prefix FP16/BF16` + `Action Expert BF16`）后，RTX 3090 端到端速度即达 **16.09 ms（62.1 Hz）**、显存降至 **776 MB**，但 `val10` 50 帧精度门禁立刻捕获到 **1.59 mm 均值 / 10.41 mm 最大轨迹漂移**（`T6-raw`）。

- **根因**：SmolVLA 在图像特征进入 VLM 文本层前乘以 `sqrt(960) ≈ 31.0`，进入 `LlamaRMSNorm`（`mean(x²) -> rsqrt`）求平方后极易突破 FP16 上限 `65,504` 导致饱和溢出。
- **修复（[`scripts/bench_smolvla_trt_fp32norm.py`](scripts/bench_smolvla_trt_fp32norm.py)）**：解析 TensorRT `INetworkDefinition`，在 `trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS` 约束下，仅将 **418** 个 `RMSNorm / Reduce / Pow / Sqrt / Div` 算子锁定为 `FP32`，保留全部 GEMM / MatMul / Attention 在 16-bit TensorCore 计算。
- **双平台结果**：轨迹误差直接下降 **55x**（RTX 3090 `1.59 mm → 28.7 μm` / Jetson AGX Orin TRT 10.3 **`30.4 μm`**），且**零时延代价**（`16.09 → 16.07 ms`）。

### 3. 纯 C++17 零 Python 管线与跨平台 FP16 / INT8 工程权衡（`E` & `C`）
- **自定义融合 CUDA 预处理核（[`cpp/preprocess_kernel.cu`](cpp/preprocess_kernel.cu)）**：手写 `32×8` warp 合并访存核，单 pass 完成原图 `480×640×3 uint8` ROI 裁剪 + FMA ImageNet 归一化 + `HWC → NCHW`，RTX 3090 压至 **31–35 μs（12.7x）**，Jetson Orin 压至 **26–27 μs（14.8–15.8x）**。
- **CUDA Graph 治理尾延迟**：将 `H2D + 融合核 + enqueueV3 + D2H` 整链捕获后，`E` FP16 P99 时延在 Windows WDDM 下降低 **3.5x**（`1.496 → 0.424 ms`），在 Jetson Linux 下降低 **2.0x**（`2.117 → 1.066 ms`）。
- **双平台一致的 FP16 vs INT8 权衡**：基于与 `val10` 严格不重叠的 200 帧训练图实现 `IInt8EntropyCalibrator2` PTQ，引擎可缩至 `11–12 MB`（`0.23 ms` 3090 / `0.82 ms` Orin）；但安全关键的二分类确认头 `C` 在两平台上均复现同一帧边界翻转（`49/50`），而 FP16 保持 **50/50（100%）** 决策一致，因此双平台均推荐 **FP16 + CUDA Graph** 为首选工作点。

---

## SmolVLA 渐进消融实验汇总（`val10` 50 帧 = 2,500 步动作）

| 平台与配置阶段 | 冷启动 | 显存 / `.plan` | P50 | P99 | 帧率 | 同硬件加速比 | `xyz` 均值 / 最大误差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **RTX 3090 — P0：官方 PyTorch Eager 基线** | 77.94 s | 1,116 MB | 511.07 ms | 587.27 ms | 1.96 Hz | 1.0x | 基准（Ref） |
| RTX 3090 — A1：PyTorch 图级去冗余 FP32（135-tok, Odd-KV, SDPA） | — | 1,139 MB | 259.27 ms | 291.95 ms | 3.9 Hz | 2.0x | 24.6 μm / 0.482 mm |
| RTX 3090 — A2：PyTorch BF16 Eager（验证 launch-bound） | — | 952 MB | 278.33 ms | 295.28 ms | 3.6 Hz | 1.8x | 24.0 μm / 0.500 mm |
| RTX 3090 — A3：PyTorch BF16 + 全链路 CUDA Graph | — | 961 MB | 34.70 ms | 35.23 ms | 28.8 Hz | 14.7x | 24.0 μm / 0.500 mm |
| RTX 3090 — A4：PyTorch FP16 + 全链路 CUDA Graph | — | 972 MB | 33.71 ms | 33.83 ms | 29.7 Hz | 15.2x | 22.3 μm / 0.485 mm |
| RTX 3090 — T1：纯 TRT 10.7 BF16（异步流） | 1.12 s | 1,516 MB | 42.98 ms | 47.29 ms | 23.3 Hz | 11.9x | 27.0 μm / 0.408 mm |
| RTX 3090 — T2：纯 TRT 10.7 BF16 + 全链路 CUDA Graph | 1.11 s | 1,480 MB | 31.75 ms | 32.17 ms | 31.5 Hz | 16.1x | 27.0 μm / 0.408 mm |
| RTX 3090 — T4：纯 TRT 10.7 FP16 + 全链路 CUDA Graph | 1.07 s | 1,248 MB | 23.42 ms | 23.58 ms | 42.7 Hz | 21.8x | 26.8 μm / 0.375 mm |
| *RTX 3090 — T6-raw：混合精度 TRT（未锁 RMSNorm — 溢出失败）* | 0.79 s | 776 MB | 16.09 ms | 16.24 ms | 62.1 Hz | 31.8x | *1.594 mm / 10.410 mm* |
| **RTX 3090 — T6-verified：混合精度 TRT + FP32-RMSNorm + Graph** | **0.78 s** | **776 MB** | **16.07 ms** | **16.30 ms** | **62.2 Hz** | **31.8x** | **28.7 μm / 0.421 mm** |
| **Jetson Orin — O0：Orin 原生 PyTorch Eager 基线（生产同款）** | 23.04 s | 1,115 MB alloc | 548.05 ms | 556.93 ms | 1.82 Hz | 1.0x | 22.0 μm / 0.701 mm *(vs 3090)* |
| Jetson Orin — O0b：Orin 原生 PyTorch BF16 Eager（ARM launch-bound） | 22.09 s | 925 MB alloc | 613.67 ms | 635.56 ms | 1.63 Hz | 0.89x | 21.9 μm / 0.702 mm *(vs 3090)* |
| Jetson Orin — O1：混合精度 TRT 10.3 + FP32-RMSNorm（异步流） | 0.66 s | 666 MB `.plan` | 53.86 ms | 54.33 ms | 18.6 Hz | 10.2x | 30.4 μm / 1.134 mm |
| **Jetson Orin — O2：混合精度 TRT 10.3 + FP32-RMSNorm + Graph** | **0.58 s** | **666 MB `.plan`** | **47.43 ms** | **48.75 ms** | **21.1 Hz** | **11.6x** | **30.4 μm / 1.134 mm** |

完整双平台测试报告与原始 JSON 数据见 [`benchmarks/REPORT.md`](benchmarks/REPORT.md) 与 [`benchmarks/`](benchmarks/)。

---

## 仓库目录结构

```text
micromani-trt-deploy/
├── cpp/                                   # 阶段一：纯 C++17 TensorRT 10.x + 融合 CUDA 核
│   ├── CMakeLists.txt                     # 参数化 TRT_ROOT 与 CUDA 架构（SM 8.6 3090 / SM 8.7 Orin）
│   ├── preprocess_kernel.cuh / .cu        # 32x8 warp 合并访存融合核（ROI + FMA 归一化 + HWC->NCHW）
│   ├── int8_calibrator.hpp                # 自定义 IInt8EntropyCalibrator2（复用融合 CUDA 核）
│   ├── trt_engine.hpp                     # TRT 10.x IBuilder/IRuntime/enqueueV3 + 锁页内存 + CUDA Graph
│   └── main.cpp                           # 独立 C++17 精度与时延基准测试入口
├── scripts/                               # 阶段零与阶段二：Profiling、ONNX 导出与混合精度 TRT 10.x
│   ├── _env.py                            # 公共路径参数与 TensorRT/CUDA 库注册
│   ├── profile_phase0.py                  # PyTorch 基线分层耗时与 NVTX 打点
│   ├── export_ec_onnx.py                  # E/C 静态 ONNX 导出、ORT CUDA EP 对齐与 C++ 二进制打包
│   ├── bench_smolvla_pytorch_opt.py       # PyTorch 渐进消融（A1-A4）
│   ├── export_smolvla_trt.py              # 3 子图 ONNX 导出 + TRT BF16/FP16 构建 + 静态常量打包
│   ├── bench_smolvla_trt.py               # 纯 TRT 10.x BF16/FP16 Stream 与 CUDA Graph 评测
│   ├── bench_smolvla_trt_hybrid.py        # 混合精度 TRT 运行器
│   ├── bench_smolvla_trt_fp32norm.py      # 锁 418 层 FP32-RMSNorm 修复溢出与验证评测
│   ├── bench_orin_ec_pytorch.py           # Jetson Orin 原生 PyTorch E/C 基线（零 torchvision 依赖）
│   ├── bench_orin_smolvla_pytorch.py      # Jetson Orin 原生 PyTorch SmolVLA 基线 + tegrastats
│   └── bench_orin_smolvla_trt.py          # Jetson Orin SM 8.7 TRT 10.3 SmolVLA 构建与 tegrastats 评测
└── benchmarks/                            # 双平台（RTX 3090 + Jetson Orin）评测报告与原始 JSON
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

## 快速复现指南（接入自有权重与验证包）

### 1. 环境依赖
- NVIDIA GPU：Ampere SM 8.6+ 桌面/工控机显卡（如 RTX 3090）或 **Jetson AGX Orin**（SM 8.7，JetPack 6 / L4T R36）
- CUDA Toolkit 12.x + **TensorRT 10.x SDK**（Windows/Linux x64 使用 `10.7`，Jetson Orin 使用 JetPack 自带 `10.3`）
- CMake ≥ 3.22、Ninja / Make、C++17 编译器（MSVC 2022 或 GCC ≥ 11）
- Python ≥ 3.10，`pip install -r requirements.txt`

### 2. 编译并运行纯 C++17 `E` / `C` 基准（阶段一）
```bash
# 导出 ONNX 并打包 C++ 二进制测试数据
python scripts/export_ec_onnx.py \
  --ckpt-e /path/to/eye_img_state.pt \
  --ckpt-c /path/to/confirm_full.pt \
  --plr-check /path/to/plr_check.npz \
  --artifacts-dir ./artifacts

# RTX 3090 (Windows/Linux x64, SM 8.6) 编译
cmake -S cpp -B cpp/build -G Ninja \
  -DTRT_ROOT="$TRT_ROOT" \
  -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build cpp/build

# Jetson AGX Orin (Linux aarch64, SM 8.7, 系统 TRT 位于 /usr) 原生编译
cmake -S cpp -B cpp/build \
  -DTRT_ROOT=/usr \
  -DCMAKE_CUDA_ARCHITECTURES=87
cmake --build cpp/build -j$(nproc)

# 运行 FP32 / FP16 / INT8 PTQ + CUDA Graph 基准
./cpp/build/ec_trt_bench --artifacts-dir ./artifacts --output ./benchmarks/phase1_cpp_ec.json
```

### 3. 导出并评测 SmolVLA 混合精度 TensorRT 10.x（阶段二）
```bash
# Step A（工控机）：导出 3 个静态 ONNX 子图 + 静态常量与引擎
python scripts/export_smolvla_trt.py \
  --ckpt-brel /path/to/smolvla/pretrained_model \
  --artifacts-dir ./artifacts \
  --benchmarks-dir ./benchmarks

# Step B（RTX 3090）：构建锁 FP32-RMSNorm 引擎并运行验证评测
python scripts/bench_smolvla_trt_fp32norm.py \
  --mode bench \
  --artifacts-dir ./artifacts \
  --benchmarks-dir ./benchmarks

# Step C（Jetson AGX Orin）：运行原生 PyTorch 基线、构建 SM 8.7 TRT 10.3 引擎并采集 tegrastats
python3 scripts/bench_orin_ec_pytorch.py --artifacts-dir ./artifacts --benchmarks-dir ./benchmarks
python3 scripts/bench_orin_smolvla_pytorch.py --ckpt-dir /path/to/smolvla/pretrained_model --vlm-dir /path/to/SmolVLM2-500M --artifacts-dir ./artifacts --benchmarks-dir ./benchmarks
python3 scripts/bench_orin_smolvla_trt.py --artifacts-dir ./artifacts --benchmarks-dir ./benchmarks

# 可选：Nsight Systems 采集端到端时间线
nsys profile --trace=cuda,nvtx -o phase2_trt_optimized \
  python scripts/bench_smolvla_trt_fp32norm.py --mode nsys --artifacts-dir ./artifacts
```

---

## License

基于 [MIT License](LICENSE) 开源。
