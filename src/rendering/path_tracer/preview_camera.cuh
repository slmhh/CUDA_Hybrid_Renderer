#pragma once

#include "camera.cuh"
#include "../render_settings.hpp"
#include "../../scene/scene_camera.hpp"

// 在 CPU 上将同一帧的相机参数转换为 CUDA 生成射线所需的基向量和像素步长。
inline bool make_preview_camera(const camera_frame& view, const path_trace_settings& settings,
                                camera& cam) {
    if (!view.valid() || !std::isfinite(settings.resolution_scale) ||
        settings.resolution_scale <= 0 || settings.spp <= 0 || settings.max_depth <= 0) return false;

    const double scale = std::min({static_cast<double>(settings.resolution_scale),
                                   1920.0 / view.width, 1080.0 / view.height});
    cam.image_width = std::max(1, static_cast<int>(std::lround(view.width * scale)));
    const int height = std::max(1, static_cast<int>(std::lround(view.height * scale)));
    cam.aspect_ratio = view.aspect();
    cam.vfov = view.lens.fov_degrees;
    cam.lookfrom = point3(view.eye.x,view.eye.y,view.eye.z);
    cam.lookat = point3(view.target.x,view.target.y,view.target.z);
    cam.vup = vec3(view.up.x,view.up.y,view.up.z);
    cam.focus_dist = math3d::length(view.eye - view.target);
    cam.defocus_angle = 0;
    cam.samples_per_pixel = settings.spp;
    cam.max_depth = settings.max_depth;
    cam.initialize(height);

    // get_ray 的方向没有归一化，沿前向轴的分量恒为 focus_dist。
    // 平面深度 z 对应射线参数 t = z / focus_dist，不能直接使用 z。
    cam.primary_interval = interval(view.lens.near_plane / cam.focus_dist,
                                    view.lens.far_plane / cam.focus_dist);
    return true;
}
