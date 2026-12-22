#pragma once

#include "device_buffer.cuh"
#include <vector>

// 一帧线性 HDR 输出
class device_framebuffer {
    device_buffer<float3> pixels_;
    int width_ = 0;
    int height_ = 0;

public:
    bool resize(int width, int height, std::string& error){
        if(width <= 0 || height <= 0 ||
            static_cast<std::size_t>(width) > std::numeric_limits<std::size_t>::max() / height){
            error = "Invalid framebuffer dimensions.";
            return false;
        }
        if(!pixels_.resize(static_cast<std::size_t>(width) * height, error)){
            return false;
        }
        width_ = width;
        height_ = height;
        return true;
    }

    float3* data() noexcept {
        return pixels_.data();
    }
    const float3* data() const noexcept {
        return pixels_.data();
    }
    int width() const noexcept {
        return data() ? width_ : 0;
    }
    int height() const noexcept {
        return data() ? height_ : 0;
    }
    std::size_t pixel_count() const noexcept {
        return pixels_.size();
    }
    std::size_t size_bytes() const noexcept {
        return pixel_count() * sizeof(float3);
    }

    bool download(std::vector<float3>& host, std::string& error) const {
        if(!data()){
            error = "Framebuffer is not allocated.";
            return false;
        }
        host.resize(pixel_count());
        return pixels_.download(host.data(), host.size(), error);
    }
};
