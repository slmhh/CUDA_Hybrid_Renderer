#ifndef RENDERER_CUH
#define RENDERER_CUH

#include "camera.cuh"
#include "light.cuh"
#include"../../geometry/hittable_list.cuh"
#include "../../gpu/cuda/device_framebuffer.cuh"
#include "../../gpu/cuda/cuda_timer.cuh"

#include <string>

// 调度每像素采样并写入线性 HDR 均值。调用方持有帧缓冲，成功返回时 GPU 已完成写入。
bool render_path_trace(
    const camera& cam,
    const hittable_list& world,
    const sphere_light& area_light,
    unsigned long long seed,
    device_framebuffer& framebuffer,
    std::string& error_message,

    cuda_timer* timer = nullptr,
    float* kernel_ms = nullptr
);

#endif
