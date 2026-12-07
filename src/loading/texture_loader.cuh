#ifndef TEXTURE_LOADER_CUH
#define TEXTURE_LOADER_CUH

#include "../../third_party/stb_image.h"

#include<cuda_runtime.h>
#include<cstddef>
#include<string>
#include<memory>

// 一张已上传到 GPU 的纹理及其尺寸。
struct gpu_texture_image {
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
};

struct texture_channel_stats{
    unsigned int min_value = 255;
    unsigned int max_value = 0;
    double average = 0.0;
};

struct cuda_device_free{
    void operator()(unsigned char* pixels) const {
        if(pixels != nullptr){
            cudaFree(pixels);
        }
    }
};

using cuda_device_buff = std::unique_ptr<unsigned char,cuda_device_free>;

inline bool load_and_upload_rgba_texture(
    const std::string& path,
    unsigned char*& device_pixels,
    int& width,
    int& height,
    int& source_channels,
    texture_channel_stats* red_stats,
    std::string& error_message
) {
    device_pixels = nullptr;
    width = 0;
    height = 0;
    source_channels = 0;
    if (red_stats != nullptr) {
        *red_stats = texture_channel_stats{};
    }

    unsigned char* host_pixels = stbi_load(
        path.c_str(),
        &width,
        &height,
        &source_channels,
        4
    );

    if(host_pixels == nullptr){
        const char* reason = stbi_failure_reason();
        error_message = "图片加载失败: ";
        error_message += reason != nullptr ? reason : "未知错误";
        return false;
    }

    const size_t pixel_count = static_cast<size_t>(width) * height;
    const size_t image_bytes = pixel_count * 4;

    if (red_stats != nullptr) {
        double red_sum = 0.0;
        for (size_t pixel = 0; pixel < pixel_count; pixel++) {
            const unsigned int red = host_pixels[pixel * 4];
            if (red < red_stats->min_value) {
                red_stats->min_value = red;
            }
            if (red > red_stats->max_value) {
                red_stats->max_value = red;
            }
            red_sum += red;
        }
        red_stats->average = red_sum / pixel_count;
    }

    cudaError_t result = cudaMalloc(reinterpret_cast<void**>(&device_pixels), image_bytes);

    if(result == cudaSuccess){
        result = cudaMemcpy(
            device_pixels,
            host_pixels,
            image_bytes,
            cudaMemcpyHostToDevice
        );
    }

    stbi_image_free(host_pixels);

    if(result != cudaSuccess){
        error_message = std::string("CUDA 材质上传失败: ") + cudaGetErrorString(result);

        if(device_pixels != nullptr){
            cudaFree(device_pixels);
            device_pixels = nullptr;
        }
        return false;
    }

    error_message.clear();
    return true;
}
#endif
