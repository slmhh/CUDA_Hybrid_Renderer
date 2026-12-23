#include "../../src/rendering/path_tracer/renderer.cuh"
#include "../../src/gpu/cuda/device_scene.cuh"
#include "../../src/scene/scene_builder.cuh"
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

// 通过公开的渲染入口检查采样调度、积分器和线性 HDR 输出。
int main() {
    camera cam;
    cam.image_width = 37; // 故意让最后一个线程块只有部分像素有效
    cam.aspect_ratio = 2.0f;
    cam.samples_per_pixel = 4;
    cam.max_depth = 1;
    cam.initialize();

    constexpr unsigned long long seed = 2026ULL;
    device_framebuffer frame;
    cuda_timer timer;
    float elapsed = -1.0f;
    std::string error;
    const sphere_light disabled{};
    const hittable_list sky{};
    std::vector<float3> first, second;

    // 空场景只返回天空颜色。计时开关不应改变同一像素的随机数序列。
    if (!render_path_trace(cam, sky, disabled, seed, frame, error) ||
        !frame.download(first, error) ||
        !render_path_trace(cam, sky, disabled, seed, frame, error, &timer, &elapsed) ||
        !frame.download(second, error)) {
        std::fprintf(stderr, "Sky render failed: %s\n", error.c_str());
        return 1;
    }
    if (first.size() != static_cast<size_t>(cam.image_width) * cam.image_height ||
        second.size() != first.size() || !std::isfinite(elapsed) || elapsed < 0) return 1;
    for (size_t i = 0; i < first.size(); ++i) {
        const auto a = first[i], b = second[i];
        if (!(a.x >= 0.5f && a.x <= 1.0f && a.y >= 0.69f && a.y <= 1.0f) ||
            a.z != 1.0f || a.x != b.x || a.y != b.y || a.z != b.z) {
            std::fprintf(stderr, "Sky mismatch at pixel %zu\n", i);
            return 1;
        }
    }
    std::puts("[PASS] Fixed seed with and without timing");

    // 发光球包围相机。即使只允许一次求交，每条路径也必须返回完整自发光。
    // 大于 1 的分量可检测提前裁剪，多样本均值应和单样本亮度相同。
    const color emission(4.0f, 1.5f, 0.25f);
    scene_builder scene;
    device_scene gpu;
    if (scene.add_sphere(cam.lookfrom, 5.0f,
                         make_emissive_lambertian(color(0, 0, 0), emission)) < 0 ||
        !scene.build_acceleration() || !gpu.upload(scene, error) ||
        !render_path_trace(cam, gpu.view(), disabled, seed, frame, error) ||
        !frame.download(second, error)) {
        std::fprintf(stderr, "Emission render failed: %s\n", error.c_str());
        return 1;
    }
    if (second.size() != first.size()) return 1;
    for (const auto& pixel : second) {
        if (pixel.x != emission.x || pixel.y != emission.y || pixel.z != emission.z) {
            std::fprintf(stderr, "Unexpected linear HDR emission\n");
            return 1;
        }
    }
    std::puts("[PASS] Linear HDR emission at depth one");

    cam.max_depth = 0;
    if (render_path_trace(cam, sky, disabled, seed, frame, error) || error.empty()) return 1;
    std::puts("[PASS] Invalid depth rejected");
    return 0;
}
