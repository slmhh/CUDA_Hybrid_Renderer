#pragma once

#include <cstddef>

// 一帧的分段计时，按需采集，不参与图像缓存判断
struct path_trace_profile{
    float kernel_ms         = 0.0f;     // GPU 路径追踪耗时
    double render_cpu_ms    = 0.0;      // CPU 侧调用渲染函数并等待执行完成的时间
    double steady_ms        = 0.0;      // 与 GLFW 同帧配对的主机单调时钟耗时
    double download_ms      = 0.0;      // CUDA 显存到 CPU 内存下载耗时
    double upload_ms        = 0.0;      // CPU 内存到 OpenGL 纹理上传耗时
    double total_ms         = 0.0;      // 端到端显示耗时
    std::size_t image_bytes = 0;        // 单张 HDR 图像大小，单位字节
};
