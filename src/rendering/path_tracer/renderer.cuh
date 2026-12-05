#ifndef RENDERER_CUH
#define RENDERER_CUH

#include"camera.cuh"
#include"../../geometry/hittable_list.cuh"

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

    // 对样本取平均，再进行 gamma 2.0 校正，映射到 [0,1] 显示范围。
    const float scale = 1.0f / cam.samples_per_pixel;
    const float red = linear_to_srgb(pixel_color.x * scale);
    const float green = linear_to_srgb(pixel_color.y * scale);
    const float blue = linear_to_srgb(pixel_color.z * scale);

    output[pixel_index] = make_float3(
        fminf(red, 0.999f),
        fminf(green, 0.999f),
        fminf(blue, 0.999f)
    );
}

inline bool render_path_trace(
    const camera& cam,
    const hittable_list& world,
    const sphere_light& area_light,
    unsigned long long seed,
    std::vector<float3>& host_output,
    std::string& error_message
){
    if(cam.image_width <= 0 ||
        cam.image_height <= 0 ||
        cam.samples_per_pixel <= 0){
        error_message = "Invalid camera render settings.";
        return false;
    }

    const int width = cam.image_width;
    const int height = cam.image_height;
    const size_t pixel_count = static_cast<size_t>(width) * height;
    const size_t image_bytes = pixel_count * sizeof(float3);

    host_output.resize(pixel_count);

    float3* device_output = nullptr;
    cudaError_t error = cudaMalloc(&device_output,image_bytes);

    if(error != cudaSuccess){
        error_message = std::string("cudaMalloc failed: ") + cudaGetErrorString(error);
        return false;
    }

    constexpr int block_size = 16;
    const dim3 block(block_size, block_size);
    const dim3 grid(
        (width + block_size - 1) / block_size,
        (height + block_size - 1) / block_size
    );

    render_mesh<<<grid, block>>>(
        device_output,
        cam,
        world,
        area_light,
        seed
    );

    error = cudaGetLastError();
    if(error != cudaSuccess){
        error_message = std::string("CUDA lunch failed: ") + cudaGetErrorString(error);
    }
    error = cudaDeviceSynchronize();
    if(error != cudaSuccess){
        error_message = std::string("CUDA execution error: ") + cudaGetErrorString(error);
    }
    error = cudaMemcpy(
        host_output.data(),
        device_output,
        image_bytes,
        cudaMemcpyDeviceToHost
    );
    
    if(error != cudaSuccess){
        error_message = std::string("CUDA rendering failed: ") + cudaGetErrorString(error);
        return false;
    }

    cudaFree(device_output);
    error_message.clear();
    return true;
}

#endif