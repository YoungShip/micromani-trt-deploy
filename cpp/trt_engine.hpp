#pragma once
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "int8_calibrator.hpp"
#include "preprocess_kernel.cuh"

#define CUDA_CHECK(call)                                                              \
    do {                                                                              \
        cudaError_t err__ = (call);                                                   \
        if (err__ != cudaSuccess) {                                                   \
            char buf__[512];                                                          \
            std::snprintf(buf__, sizeof(buf__), "CUDA error %s:%d: %s",               \
                          __FILE__, __LINE__, cudaGetErrorString(err__));             \
            throw std::runtime_error(buf__);                                          \
        }                                                                             \
    } while (0)

class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::fprintf(stderr, "[TRT][%d] %s\n", static_cast<int>(severity), msg);
        }
    }
};

enum class PrecisionMode { FP32, FP16, INT8, INT8_FP16HEAD };

inline const char* precision_name(PrecisionMode m) {
    switch (m) {
        case PrecisionMode::FP32: return "fp32";
        case PrecisionMode::FP16: return "fp16";
        case PrecisionMode::INT8: return "int8";
        case PrecisionMode::INT8_FP16HEAD: return "int8_fp16head";
    }
    return "unknown";
}

struct StageTimingsMs {
    float h2d_ms{0.f};
    float preprocess_ms{0.f};
    float trt_ms{0.f};
    float d2h_ms{0.f};
    double e2e_ms{0.0};
};

class EcTrtRunner {
public:
    EcTrtRunner(
        const std::string& model_name,
        const std::string& onnx_path,
        const std::string& engine_path,
        bool has_state,
        int out_dim,
        PrecisionMode mode,
        MicroManiInt8Calibrator* calibrator = nullptr,
        bool force_rebuild = false)
        : model_name_(model_name),
          has_state_(has_state),
          out_dim_(out_dim),
          mode_(mode),
          params_(make_micromani_roi_params()) {
        frame_bytes_ = static_cast<size_t>(params_.src_w) * params_.src_h * 3;
        img_floats_ = static_cast<size_t>(params_.dst_w) * params_.dst_h * 3;

        std::vector<char> plan_bytes;
        if (!force_rebuild && std::filesystem::exists(engine_path)) {
            plan_bytes = read_file(engine_path);
            build_time_s_ = 0.0;
        } else {
            auto t0 = std::chrono::steady_clock::now();
            plan_bytes = build_engine(onnx_path, mode, calibrator);
            auto t1 = std::chrono::steady_clock::now();
            build_time_s_ = std::chrono::duration<double>(t1 - t0).count();
            auto parent = std::filesystem::path(engine_path).parent_path();
            if (!parent.empty()) std::filesystem::create_directories(parent);
            write_file(engine_path, plan_bytes);
        }
        engine_bytes_ = plan_bytes.size();

        runtime_.reset(nvinfer1::createInferRuntime(logger_));
        if (!runtime_) throw std::runtime_error("createInferRuntime failed");
        engine_.reset(runtime_->deserializeCudaEngine(plan_bytes.data(), plan_bytes.size()));
        if (!engine_) throw std::runtime_error("deserializeCudaEngine failed");
        context_.reset(engine_->createExecutionContext());
        if (!context_) throw std::runtime_error("createExecutionContext failed");

        device_mem_bytes_ = engine_->getDeviceMemorySizeV2();

        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        CUDA_CHECK(cudaMallocHost(&h_pinned_frame_, frame_bytes_));
        CUDA_CHECK(cudaMalloc(&d_raw_frame_, frame_bytes_));
        CUDA_CHECK(cudaMalloc(&d_img_, img_floats_ * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_, static_cast<size_t>(out_dim_) * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_pinned_out_, static_cast<size_t>(out_dim_) * sizeof(float)));
        if (has_state_) {
            CUDA_CHECK(cudaMallocHost(&h_pinned_state_, 2 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_state_, 2 * sizeof(float)));
        }

        // Bind static TensorRT 10.x tensor addresses
        const char* out_name = has_state_ ? "dx_dy" : "prob";
        if (!context_->setTensorAddress("img", d_img_))
            throw std::runtime_error("setTensorAddress(img) failed");
        if (has_state_) {
            if (!context_->setTensorAddress("state", d_state_))
                throw std::runtime_error("setTensorAddress(state) failed");
        }
        if (!context_->setTensorAddress(out_name, d_out_))
            throw std::runtime_error("setTensorAddress(out) failed");

        for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaEventCreate(&ev_[i]));

        // Warmup once before CUDA Graph capture
        std::memset(h_pinned_frame_, 0, frame_bytes_);
        if (has_state_) {
            h_pinned_state_[0] = 0.f;
            h_pinned_state_[1] = 0.f;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_raw_frame_, h_pinned_frame_, frame_bytes_, cudaMemcpyHostToDevice, stream_));
        if (has_state_) {
            CUDA_CHECK(cudaMemcpyAsync(d_state_, h_pinned_state_, 2 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        }
        launch_fused_roi_norm_hwc2nchw(d_raw_frame_, d_img_, params_, stream_);
        if (!context_->enqueueV3(stream_)) throw std::runtime_error("warmup enqueueV3 failed");
        CUDA_CHECK(cudaMemcpyAsync(h_pinned_out_, d_out_, out_dim_ * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        // Capture full H2D + fused preprocess + TRT enqueueV3 + D2H CUDA Graph
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        CUDA_CHECK(cudaMemcpyAsync(d_raw_frame_, h_pinned_frame_, frame_bytes_, cudaMemcpyHostToDevice, stream_));
        if (has_state_) {
            CUDA_CHECK(cudaMemcpyAsync(d_state_, h_pinned_state_, 2 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        }
        launch_fused_roi_norm_hwc2nchw(d_raw_frame_, d_img_, params_, stream_);
        if (!context_->enqueueV3(stream_)) throw std::runtime_error("graph capture enqueueV3 failed");
        CUDA_CHECK(cudaMemcpyAsync(h_pinned_out_, d_out_, out_dim_ * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph_));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec_, graph_, 0));
    }

    ~EcTrtRunner() {
        if (graph_exec_) cudaGraphExecDestroy(graph_exec_);
        if (graph_) cudaGraphDestroy(graph_);
        for (int i = 0; i < 5; ++i) if (ev_[i]) cudaEventDestroy(ev_[i]);
        if (h_pinned_frame_) cudaFreeHost(h_pinned_frame_);
        if (h_pinned_state_) cudaFreeHost(h_pinned_state_);
        if (h_pinned_out_) cudaFreeHost(h_pinned_out_);
        if (d_raw_frame_) cudaFree(d_raw_frame_);
        if (d_img_) cudaFree(d_img_);
        if (d_state_) cudaFree(d_state_);
        if (d_out_) cudaFree(d_out_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    // Standard async stream execution with per-stage CUDA Event timing
    void infer_stream(
        const uint8_t* frame_rgb_480x640,
        const float* norm_state_2d,
        float* out_host,
        StageTimingsMs* timings = nullptr,
        bool stage_pinned_included = false) {
        auto t0 = std::chrono::steady_clock::now();
        if (stage_pinned_included) {
            std::memcpy(h_pinned_frame_, frame_rgb_480x640, frame_bytes_);
            if (has_state_) std::memcpy(h_pinned_state_, norm_state_2d, 2 * sizeof(float));
        }
        const uint8_t* src_ptr = stage_pinned_included ? h_pinned_frame_ : frame_rgb_480x640;
        const float* st_ptr = stage_pinned_included ? h_pinned_state_ : norm_state_2d;

        if (timings) CUDA_CHECK(cudaEventRecord(ev_[0], stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_raw_frame_, src_ptr, frame_bytes_, cudaMemcpyHostToDevice, stream_));
        if (has_state_) {
            CUDA_CHECK(cudaMemcpyAsync(d_state_, st_ptr, 2 * sizeof(float), cudaMemcpyHostToDevice, stream_));
        }
        if (timings) CUDA_CHECK(cudaEventRecord(ev_[1], stream_));

        launch_fused_roi_norm_hwc2nchw(d_raw_frame_, d_img_, params_, stream_);
        if (timings) CUDA_CHECK(cudaEventRecord(ev_[2], stream_));

        if (!context_->enqueueV3(stream_)) throw std::runtime_error("enqueueV3 failed");
        if (timings) CUDA_CHECK(cudaEventRecord(ev_[3], stream_));

        CUDA_CHECK(cudaMemcpyAsync(h_pinned_out_, d_out_, out_dim_ * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        if (timings) CUDA_CHECK(cudaEventRecord(ev_[4], stream_));

        CUDA_CHECK(cudaStreamSynchronize(stream_));
        std::memcpy(out_host, h_pinned_out_, out_dim_ * sizeof(float));
        auto t1 = std::chrono::steady_clock::now();

        if (timings) {
            CUDA_CHECK(cudaEventElapsedTime(&timings->h2d_ms, ev_[0], ev_[1]));
            CUDA_CHECK(cudaEventElapsedTime(&timings->preprocess_ms, ev_[1], ev_[2]));
            CUDA_CHECK(cudaEventElapsedTime(&timings->trt_ms, ev_[2], ev_[3]));
            CUDA_CHECK(cudaEventElapsedTime(&timings->d2h_ms, ev_[3], ev_[4]));
            timings->e2e_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
    }

    // CUDA Graph replay (single launch for H2D + fused kernel + TRT enqueueV3 + D2H)
    // Caller writes directly into pinned_frame_ptr() / pinned_state_ptr()
    uint8_t* pinned_frame_ptr() { return h_pinned_frame_; }
    float* pinned_state_ptr() { return h_pinned_state_; }

    double infer_graph(float* out_host) {
        auto t0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaGraphLaunch(graph_exec_, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        std::memcpy(out_host, h_pinned_out_, out_dim_ * sizeof(float));
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    double build_time_s() const { return build_time_s_; }
    size_t engine_bytes() const { return engine_bytes_; }
    size_t device_mem_bytes() const { return device_mem_bytes_; }

private:
    std::vector<char> build_engine(
        const std::string& onnx_path,
        PrecisionMode mode,
        MicroManiInt8Calibrator* calibrator) {
        auto builder = std::unique_ptr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(logger_));
        if (!builder) throw std::runtime_error("createInferBuilder failed");

        auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(
            builder->createNetworkV2(1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH)));
        if (!network) throw std::runtime_error("createNetworkV2 failed");

        auto parser = std::unique_ptr<nvonnxparser::IParser>(nvonnxparser::createParser(*network, logger_));
        if (!parser->parseFromFile(onnx_path.c_str(), static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
            throw std::runtime_error("ONNX parse failed for: " + onnx_path);
        }

        auto config = std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
        config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30); // 1 GiB

        if (mode == PrecisionMode::FP16) {
            config->setFlag(nvinfer1::BuilderFlag::kFP16);
        } else if (mode == PrecisionMode::INT8 || mode == PrecisionMode::INT8_FP16HEAD) {
            if (!calibrator) throw std::runtime_error("INT8 mode requires calibrator");
            config->setFlag(nvinfer1::BuilderFlag::kINT8);
            config->setFlag(nvinfer1::BuilderFlag::kFP16);
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
            config->setInt8Calibrator(calibrator);
#ifdef _MSC_VER
#pragma warning(pop)
#endif
            if (mode == PrecisionMode::INT8_FP16HEAD) {
                // Keep regression MLP head / Gemm / MatMul layers in FP32 for sub-mm accuracy
                config->setFlag(nvinfer1::BuilderFlag::kOBEY_PRECISION_CONSTRAINTS);
                for (int32_t i = 0; i < network->getNbLayers(); ++i) {
                    auto* layer = network->getLayer(i);
                    const char* lname = layer->getName();
                    if (lname && (std::strstr(lname, "head") != nullptr ||
                                  std::strstr(lname, "Gemm") != nullptr ||
                                  std::strstr(lname, "MatMul") != nullptr ||
                                  std::strstr(lname, "fc") != nullptr)) {
                        layer->setPrecision(nvinfer1::DataType::kFLOAT);
                        for (int32_t o = 0; o < layer->getNbOutputs(); ++o) {
                            layer->setOutputType(o, nvinfer1::DataType::kFLOAT);
                        }
                    }
                }
            }
        }

        auto plan = std::unique_ptr<nvinfer1::IHostMemory>(builder->buildSerializedNetwork(*network, *config));
        if (!plan) throw std::runtime_error("buildSerializedNetwork failed for " + model_name_);

        std::vector<char> out(plan->size());
        std::memcpy(out.data(), plan->data(), plan->size());
        return out;
    }

    static std::vector<char> read_file(const std::string& p) {
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("Cannot open " + p);
        std::streamsize sz = f.tellg();
        f.seekg(0, std::ios::beg);
        std::vector<char> buf(static_cast<size_t>(sz));
        f.read(buf.data(), sz);
        return buf;
    }

    static void write_file(const std::string& p, const std::vector<char>& buf) {
        std::ofstream f(p, std::ios::binary);
        f.write(buf.data(), static_cast<std::streamsize>(buf.size()));
    }

    std::string model_name_;
    bool has_state_{false};
    int out_dim_{1};
    PrecisionMode mode_{PrecisionMode::FP32};
    PreprocessParams params_{};
    size_t frame_bytes_{0};
    size_t img_floats_{0};
    double build_time_s_{0.0};
    size_t engine_bytes_{0};
    size_t device_mem_bytes_{0};

    TrtLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    cudaStream_t stream_{nullptr};
    cudaEvent_t ev_[5]{nullptr, nullptr, nullptr, nullptr, nullptr};
    cudaGraph_t graph_{nullptr};
    cudaGraphExec_t graph_exec_{nullptr};

    uint8_t* h_pinned_frame_{nullptr};
    float* h_pinned_state_{nullptr};
    float* h_pinned_out_{nullptr};
    uint8_t* d_raw_frame_{nullptr};
    float* d_img_{nullptr};
    float* d_state_{nullptr};
    float* d_out_{nullptr};
};
