#pragma once
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include "preprocess_kernel.cuh"

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4996)
#endif

class MicroManiInt8Calibrator : public nvinfer1::IInt8EntropyCalibrator2 {
public:
    MicroManiInt8Calibrator(
        const uint8_t* h_frames_rgb,
        const float* h_states_2d, // nullptr for grasp confirmation model C
        int num_samples,
        const std::string& cache_path,
        const PreprocessParams& params)
        : h_frames_(h_frames_rgb),
          h_states_(h_states_2d),
          num_samples_(num_samples),
          cache_path_(cache_path),
          params_(params) {
        frame_bytes_ = static_cast<size_t>(params.src_w) * params.src_h * 3;
        img_floats_ = static_cast<size_t>(params.dst_w) * params.dst_h * 3;
        cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
        cudaMalloc(&d_raw_, frame_bytes_);
        cudaMalloc(&d_img_, img_floats_ * sizeof(float));
        if (h_states_ != nullptr) {
            cudaMalloc(&d_state_, 2 * sizeof(float));
        }
    }

    ~MicroManiInt8Calibrator() override {
        if (d_raw_) cudaFree(d_raw_);
        if (d_img_) cudaFree(d_img_);
        if (d_state_) cudaFree(d_state_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    int32_t getBatchSize() const noexcept override { return 1; }

    bool getBatch(void* bindings[], char const* names[], int32_t nbBindings) noexcept override {
        if (cur_ >= num_samples_) return false;
        const uint8_t* src = h_frames_ + static_cast<size_t>(cur_) * frame_bytes_;
        cudaMemcpyAsync(d_raw_, src, frame_bytes_, cudaMemcpyHostToDevice, stream_);
        launch_fused_roi_norm_hwc2nchw(d_raw_, d_img_, params_, stream_);
        if (h_states_ != nullptr) {
            cudaMemcpyAsync(d_state_, h_states_ + static_cast<size_t>(cur_) * 2,
                            2 * sizeof(float), cudaMemcpyHostToDevice, stream_);
        }
        cudaStreamSynchronize(stream_);
        for (int32_t i = 0; i < nbBindings; ++i) {
            if (std::strcmp(names[i], "img") == 0) {
                bindings[i] = d_img_;
            } else if (std::strcmp(names[i], "state") == 0) {
                bindings[i] = d_state_;
            }
        }
        ++cur_;
        return true;
    }

    void const* readCalibrationCache(std::size_t& length) noexcept override {
        cache_.clear();
        std::ifstream f(cache_path_, std::ios::binary);
        if (!f.good()) {
            length = 0;
            return nullptr;
        }
        f.seekg(0, std::ios::end);
        length = static_cast<std::size_t>(f.tellg());
        f.seekg(0, std::ios::beg);
        cache_.resize(length);
        f.read(cache_.data(), static_cast<std::streamsize>(length));
        return cache_.data();
    }

    void writeCalibrationCache(void const* ptr, std::size_t length) noexcept override {
        std::ofstream f(cache_path_, std::ios::binary);
        if (f.good()) {
            f.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(length));
        }
    }

private:
    const uint8_t* h_frames_{nullptr};
    const float* h_states_{nullptr};
    int num_samples_{0};
    int cur_{0};
    std::string cache_path_;
    PreprocessParams params_{};
    size_t frame_bytes_{0};
    size_t img_floats_{0};
    cudaStream_t stream_{nullptr};
    uint8_t* d_raw_{nullptr};
    float* d_img_{nullptr};
    float* d_state_{nullptr};
    std::vector<char> cache_;
};

#ifdef _MSC_VER
#pragma warning(pop)
#endif
