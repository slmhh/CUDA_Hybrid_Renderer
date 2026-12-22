#pragma once

#include "../../third_party/stb_image.h"
#include "../gpu/cuda/device_texture.cuh"
#include <memory>

struct texture_channel_stats{
    unsigned int min_value = 255;
    unsigned int max_value = 0;
    double average = 0.0;
};

// CPU 解码结果由 unique_ptr 管理，上传后自动释放。失败时保留旧纹理和统计。
inline bool load_and_upload_rgba_texture(
    const std::string& path,
    device_texture& output,
    int& source_channels,
    texture_channel_stats* red_stats,
    std::string& error_message
) {
    int width = 0, height = 0, channels = 0;
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> host(
        stbi_load(path.c_str(), &width, &height, &channels, 4), &stbi_image_free);
    if (!host) {
        const char* reason = stbi_failure_reason();
        error_message = reason ? reason : "Image decoding failed.";
        return false;
    }
    if (!output.upload(host.get(), width, height, error_message)) return false;
    source_channels = channels;
    if (red_stats) {
        *red_stats = texture_channel_stats{};
        const auto* host_pixels = host.get();
        const size_t pixel_count = static_cast<size_t>(width) * height;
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

    return true;
}
