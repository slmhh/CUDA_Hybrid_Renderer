#pragma once

#include "image_data.hpp"
#include "../gpu/cuda/device_texture.cuh"


struct texture_channel_stats{
    unsigned int min_value = 255;
    unsigned int max_value = 0;
    double average = 0.0;
};

inline bool load_and_upload_rgba_texture(
    const std::string& path,
    device_texture& output,
    int& source_channels,
    texture_channel_stats* red_stats,
    std::string& error_message
){
    image_data image;
    if(!load_rgba_image(path, image, error_message) ||
        !output.upload(image.pixels.data(), image.width, image.height, error_message)){
            return false;
    }
    source_channels = image.source_channels;
    if(red_stats){
        *red_stats = texture_channel_stats{};
        const auto* host_pixels = image.pixels.data();
        const auto pixel_count = image.pixels.size() / 4;
        double red_sum = 0.0;
        for(size_t pixel = 0; pixel < pixel_count; pixel++){
            const unsigned int red = host_pixels[pixel * 4];
            if(red < red_stats->min_value){
                red_stats->min_value = red;
            }
            if(red > red_stats->max_value){
                red_stats->max_value = red;
            }
            red_sum += red;
        }
        red_stats->average = red_sum / pixel_count;
    }

    return true;
}
