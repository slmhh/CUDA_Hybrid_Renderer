#pragma once

#include "material.cuh"
#include "../rendering/color_space.cuh"

// 双线性过滤，对指定的 RGBA 通道读取周围四个像素，再按横向、纵向距离加权
__device__ inline float sample_image_channel(
    const unsigned char* pixels,
    int width,
    int x0,int x1,
    int y0,int y1,
    float tx,float ty,
    int channel
){
    const int i00 = (y0 * width + x0) * 4 + channel;
    const int i10 = (y0 * width + x1) * 4 + channel;
    const int i11 = (y1 * width + x1) * 4 + channel;
    const int i01 = (y1 * width + x0) * 4 + channel;

    float c00 = pixels[i00] / 255.0f;
    float c10 = pixels[i10] / 255.0f;
    float c11 = pixels[i11] / 255.0f;
    float c01 = pixels[i01] / 255.0f;

    if(channel < 3){
        c00 = srgb_to_linear(c00);
        c10 = srgb_to_linear(c10);
        c11 = srgb_to_linear(c11);
        c01 = srgb_to_linear(c01);
    }

    const float top = c00 + tx * (c10 - c00);
    const float bottom = c01 + tx * (c11 - c01);

    return top + ty * (bottom - top);
}

__device__ inline float sample_data_texture(
    const unsigned char* pixels,
    int width,
    int height,
    float u,
    float v,
    float fallback
){
    if (pixels == nullptr || width <= 0 || height <= 0) {
        return fallback;
    }

    // 将 UV 限制在有效范围，并将 V 方向翻转以匹配图像行坐标。
    u = fminf(fmaxf(u, 0.0f), 1.0f);
    v = 1.0f - fminf(fmaxf(v, 0.0f), 1.0f);

    const float x = u * (width - 1);
    const float y = v * (height - 1);

    const int x0 = static_cast<int>(floorf(x));
    const int y0 = static_cast<int>(floorf(y));
    const int x1 = (x0 + 1 < width) ? x0 + 1 : x0;
    const int y1 = (y0 + 1 < height) ? y0 + 1 : y0;

    const float tx = x - x0;
    const float ty = y - y0;

    // 数据贴图使用 R 通道，直接归一化到 [0, 1]。
    const float c00 = pixels[(y0 * width + x0) * 4 + 0] / 255.0f;
    const float c10 = pixels[(y0 * width + x1) * 4 + 0] / 255.0f;
    const float c01 = pixels[(y1 * width + x0) * 4 + 0] / 255.0f;
    const float c11 = pixels[(y1 * width + x1) * 4 + 0] / 255.0f;

    const float top = c00 + tx * (c10 - c00);
    const float bottom = c01 + tx * (c11 - c01);
    return top + ty * (bottom - top);
}


// PBR 直接使用线性 RGB。只有 Lambertian 需要按线性 Alpha 混合底色。
__device__ inline color sample_base_color(const material& mat, float u, float v) {
    if (!mat.use_image_texture || !mat.image_pixels ||
        mat.image_width <= 0 || mat.image_height <= 0) {
        return mat.albedo;
    }
    u = fminf(fmaxf(u, 0.0f), 1.0f);
    v = fminf(fmaxf(v, 0.0f), 1.0f);
    const float image_x = u * (mat.image_width - 1);
    const float image_y = (1.0f - v) * (mat.image_height - 1);

    const int x0 = static_cast<int>(floorf(image_x));
    const int y0 = static_cast<int>(floorf(image_y));
    const int x1 = (x0 + 1 < mat.image_width) ? x0 + 1 : x0;
    const int y1 = (y0 + 1 < mat.image_height) ? y0 + 1 : y0;

    const float tx = image_x - x0;
    const float ty = image_y - y0;

    const color rgb(
        sample_image_channel(
            mat.image_pixels, mat.image_width,
            x0, x1, y0, y1, tx, ty, 0
        ),
        sample_image_channel(
            mat.image_pixels, mat.image_width,
            x0, x1, y0, y1, tx, ty, 1
        ),
        sample_image_channel(
            mat.image_pixels, mat.image_width,
            x0, x1, y0, y1, tx, ty, 2
        )
    );
    if (mat.type != LAMBERTIAN) return rgb;
    const float alpha = sample_image_channel(
        mat.image_pixels, mat.image_width, x0, x1, y0, y1, tx, ty, 3
    );
    return alpha * rgb + (1.0f - alpha) * mat.albedo;
}
