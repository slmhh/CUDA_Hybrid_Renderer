#pragma once

#include "../../src/gpu/cuda/device_scene.cuh"
#include "../../src/rendering/path_tracer/renderer.cuh"
#include "../../src/rendering/image_writer.cuh"
#include <cmath>
#include <cstdio>

// 小场景共用正式渲染器。材质借用的纹理由调用者持有，直到渲染和下载完成。
inline int render_example(scene_builder& scene, camera cam, unsigned long long seed,
                          const char* path, bool smoke, bool gamma_two) {
    if (smoke) {
        cam.image_width = 320;
        cam.samples_per_pixel = 4;
    }
    cam.initialize();
    device_scene gpu;
    device_framebuffer frame;
    std::vector<float3> pixels;
    std::string error;
    if (!scene.build_acceleration()) {
        std::fprintf(stderr, "Failed to build example BVH.\n");
        return 1;
    }
    if (!gpu.upload(scene, error) ||
        !render_path_trace(cam, gpu.view(), {}, seed, frame, error) ||
        !frame.download(pixels, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }

    // 多球教学场景沿用 gamma 2，立方体沿用 sRGB。正式渲染器输出线性值。
    auto gamma = [](float v) {
        return static_cast<int>(255.99f * std::min(std::sqrt(std::max(0.0f, v)), 0.999f));
    };
    if (!write_ppm(path, pixels, frame.width(), frame.height(), gamma_two ? +gamma : linear_to_ppm_channel)) {
        std::fprintf(stderr, "Failed to write %s\n", path);
        return 1;
    }
    std::printf("%zu shapes, %d x %d, %d spp -> %s\n",
                scene.shapes().size(), frame.width(), frame.height(), cam.samples_per_pixel, path);
    return 0;
}
