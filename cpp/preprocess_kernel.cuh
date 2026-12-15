#pragma once
#include <cuda_runtime.h>
#include <cstdint>

struct PreprocessParams {
    int src_w;
    int src_h;
    int roi_x0;
    int roi_y0;
    int dst_w;
    int dst_h;
    // Precomputed FMA: out = val * scale[c] + bias[c]
    // where scale[c] = 1.0f / (255.0f * std[c]), bias[c] = -mean[c] / std[c]
    float scale[3];
    float bias[3];
};

inline PreprocessParams make_micromani_roi_params() {
    constexpr float mean[3] = {0.485f, 0.456f, 0.406f};
    constexpr float stdv[3] = {0.229f, 0.224f, 0.225f};
    PreprocessParams p{};
    p.src_w = 640;
    p.src_h = 480;
    p.roi_x0 = 252;
    p.roi_y0 = 204;
    p.dst_w = 256;
    p.dst_h = 192;
    for (int c = 0; c < 3; ++c) {
        p.scale[c] = 1.0f / (255.0f * stdv[c]);
        p.bias[c] = -mean[c] / stdv[c];
    }
    return p;
}

void launch_fused_roi_norm_hwc2nchw(
    const uint8_t* d_src_rgb_hwc,
    float* d_dst_nchw,
    const PreprocessParams& p,
    cudaStream_t stream);
