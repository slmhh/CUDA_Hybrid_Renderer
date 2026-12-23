#pragma once

#include <cstddef>
#include <limits>
#include <string>
#include <vector>

// CPU 持有的 RGBA8，首行在上。保留原始编码，颜色贴图按 sRGB、标量贴图按线性 R 使用
struct image_data {
    int width = 0;
    int height = 0;
    int source_channels = 0;
    std::vector<unsigned char> pixels;

    bool valid() const noexcept {
        return width > 0 && height > 0 &&
            static_cast<std::size_t>(width) <= std::numeric_limits<std::size_t>::max() / height / 4 &&
            pixels.size() == static_cast<std::size_t>(width) * height * 4;
    }
};

// 成功才替换 output，不修改 stb 的全局翻转设置
bool load_rgba_image(const std::string& path, image_data& output, std::string& error);
