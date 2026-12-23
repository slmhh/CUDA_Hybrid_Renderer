#pragma once
#include "../../src/gpu/cuda/device_framebuffer.cuh"
#include "../../src/geometry/hittable_list.cuh"
#include <cstdio>

// 测试与计时借用同一场景和帧缓冲。调用者先对照暴力遍历，再启动无统计计时。
bool validate_bvh(const hittable_list&, device_framebuffer&, dim3 grid, dim3 block);
bool benchmark_bvh(const hittable_list&, device_framebuffer&, dim3 grid, dim3 block);

// 保留具体的失败阶段，避免把 CUDA 错误误报成零次不一致。
inline bool cuda_ok(cudaError_t error, const char* stage) {
    if (error == cudaSuccess) {
        return true;
    }
    std::fprintf(stderr, "%s: %s\n", stage, cudaGetErrorString(error));
    return false;
}
