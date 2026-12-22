#ifndef RENDERER_CUH
#define RENDERER_CUH

#include"camera.cuh"
#include"../../geometry/hittable_list.cuh"
#include "../../gpu/cuda/device_framebuffer.cuh"
#include "../../gpu/cuda/cuda_timer.cuh"

#include <string>

// 启动路径追踪。帧缓冲由调用者持有，可选计时器和结果指针需成对提供。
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
