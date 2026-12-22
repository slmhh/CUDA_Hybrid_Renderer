#pragma once

#include "device_buffer.cuh"

// 只借用 RGBA8 像素。纹理被释放或成功替换后，须重新生成使用该地址的材质
struct gpu_texture_image {
    const unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
};

// 随对象独占像素显存。默认移动转移 buffer，移空后 view() 返回空视图
class device_texture {
    device_buffer<unsigned char> pixels_;
    int width_ = 0;
    int height_ = 0;

public:
    gpu_texture_image view() const noexcept {
        if (!pixels_.data()) return {};
        return {pixels_.data(), width_, height_};
    }

    // 先完整上传新图，避免复制失败时破坏旧纹理。
    bool upload(const unsigned char* rgba, int width, int height, std::string& error) {
        if(width <= 0 || height <= 0 ||
            static_cast<std::size_t>(width) > std::numeric_limits<std::size_t>::max() / 4 / height){
            error = "Invalid RGBA texture dimensions.";
            return false;
        }
        device_buffer<unsigned char> next;
        if(!next.upload(rgba, static_cast<std::size_t>(width) * height * 4, error)){
            return false;
        }
        pixels_ = std::move(next);
        width_ = width;
        height_ = height;
        return true;
    }
};
