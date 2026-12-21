#ifndef RENDERER_CUH
#define RENDERER_CUH

#include"camera.cuh"
#include"../../geometry/hittable_list.cuh"
#include "../../gpu/cuda/device_framebuffer.cuh"
#include "../../gpu/cuda/cuda_timer.cuh"

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstddef>
#include <string>
#include <vector>

__global__ void render_mesh(
    float3* __restrict__ output,
    camera cam,
    hittable_list world,
    sphere_light area_light,
    unsigned long long seed
){
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(x >= cam.image_width || y >= cam.image_height){
        return;
    }

    const int pixel_index = y * cam.image_width + x;
    curandState random_state;
    curand_init(seed, pixel_index, 0, &random_state);

    color pixel_color(0.0f, 0.0f, 0.0f);
    for (int sample = 0; sample < cam.samples_per_pixel; ++sample){
        const ray camera_ray = cam.get_ray(x, y, &random_state);
        pixel_color += cam.ray_color(
            camera_ray,
            world,
            area_light,
            cam.max_depth,
            &random_state
        );
    }

    // ================= 输出线性 HDR 颜色 =================
    // 每个像素的多次路径追踪结果取平均
    const float inv_spp = 1.0f / cam.samples_per_pixel;

    output[pixel_index] = make_float3(
        pixel_color.x * inv_spp,
        pixel_color.y * inv_spp,
        pixel_color.z * inv_spp
    );
}

inline bool render_path_trace(
    const camera& cam,
    const hittable_list& world,
    const sphere_light& area_light,
    unsigned long long seed,
    device_framebuffer& framebuffer,
    std::string& error_message,

    cuda_timer* timer = nullptr,
    float* kernel_ms = nullptr
){
    if(cam.image_width <= 0 ||
        cam.image_height <= 0 ||
        cam.samples_per_pixel <= 0 ||
        cam.max_depth <= 0){
        error_message = "Invalid camera render settings.";
        return false;
    }

    const int width = cam.image_width;
    const int height = cam.image_height;

    if(!framebuffer.resize(width,height,error_message)){
        return false;
    }

    constexpr int block_size = 16;
    const dim3 block(block_size,block_size);

    const dim3 grid(
        (width + block_size - 1) / block_size,
        (height + block_size - 1) / block_size
    );

    const bool profiling = (timer != nullptr && kernel_ms != nullptr);
    cudaError_t error = cudaSuccess;

    if(profiling){
        error = timer->start();
        if(error != cudaSuccess){
            error_message = cudaGetErrorString(error);
            return false;
        }
    }

    render_mesh<<<grid,block>>>(
        framebuffer.data(),
        cam,
        world,
        area_light,
        seed
    );

    error = cudaGetLastError();
    if(error != cudaSuccess){
        error_message = std::string("CUDA kernel launch failed: ")
                      + cudaGetErrorString(error);
        return false;
    }

    if(profiling){
        error = timer->stop();
        if(error == cudaSuccess){
            error = timer->elapsed_ms(*kernel_ms);
        }
    }
    else{
        error = cudaDeviceSynchronize();
    }

    if(error != cudaSuccess){
        error_message = std::string("CUDA kernel execution failed: ")
                      + cudaGetErrorString(error);
        return false;
    }
    error_message.clear();
    return true;
}

#endif