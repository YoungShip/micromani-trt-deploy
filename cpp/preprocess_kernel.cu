#include "preprocess_kernel.cuh"

__global__ void fused_roi_norm_hwc2nchw_kernel(
    const uint8_t* __restrict__ src_rgb,
    float* __restrict__ dst_nchw,
    PreprocessParams p) {
    const int dx = blockIdx.x * blockDim.x + threadIdx.x;
    const int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= p.dst_w || dy >= p.dst_h) return;

    const int sx = p.roi_x0 + dx;
    const int sy = p.roi_y0 + dy;
    const int src_idx = (sy * p.src_w + sx) * 3;

    const float r = static_cast<float>(src_rgb[src_idx + 0]);
    const float g = static_cast<float>(src_rgb[src_idx + 1]);
    const float b = static_cast<float>(src_rgb[src_idx + 2]);

    const int plane_size = p.dst_w * p.dst_h;
    const int dst_off = dy * p.dst_w + dx;

    // Coalesced planar writes along x (warp writes 32 contiguous float32s per channel)
    dst_nchw[0 * plane_size + dst_off] = fmaf(r, p.scale[0], p.bias[0]);
    dst_nchw[1 * plane_size + dst_off] = fmaf(g, p.scale[1], p.bias[1]);
    dst_nchw[2 * plane_size + dst_off] = fmaf(b, p.scale[2], p.bias[2]);
}

void launch_fused_roi_norm_hwc2nchw(
    const uint8_t* d_src_rgb_hwc,
    float* d_dst_nchw,
    const PreprocessParams& p,
    cudaStream_t stream) {
    dim3 block(32, 8);
    dim3 grid((p.dst_w + block.x - 1) / block.x, (p.dst_h + block.y - 1) / block.y);
    fused_roi_norm_hwc2nchw_kernel<<<grid, block, 0, stream>>>(d_src_rgb_hwc, d_dst_nchw, p);
}
