#pragma once

#include "../core/orbit_camera.hpp"
#include "light.hpp"
#include <cstdint>

// 垂直视场角统一用度保存。近远平面表示沿相机前向轴测量的距离。
struct camera_lens {
    float fov_degrees = 38.0f;
    float near_plane = 0.1f;
    float far_plane = 100.0f;

    bool valid() const {
        return fov_degrees > 0 && fov_degrees < 180 &&
               near_plane > 0 && far_plane > near_plane && std::isfinite(far_plane);
    }
};

// 每帧按值记录相机，避免缓存引用下一帧已修改的控制器。
struct camera_frame {
    math3d::vec3 eye{}, target{}, up{0,1,0};
    camera_lens lens{};
    int width = 0, height = 0;

    float aspect() const { return static_cast<float>(width) / height; }
    math3d::mat4 view() const { return math3d::look_at(eye, target, up); }
    math3d::mat4 projection() const {
        return math3d::perspective(math3d::radians(lens.fov_degrees), aspect(),
                                   lens.near_plane, lens.far_plane);
    }
    bool valid() const {
        const auto axis = eye - target;
        const float distance = math3d::length(axis);
        const float side = math3d::length(math3d::cross(up, axis));
        return width > 0 && height > 0 && lens.valid() && distance > 0 &&
               std::isfinite(distance) && side > 0 && std::isfinite(side);
    }
};

struct scene_settings {
    math3d::vec3 eye{4,3,6};
    math3d::vec3 target{0,-0.25f,0};
    camera_lens lens{};
    math3d::vec3 raster_ambient{0.25f,0.25f,0.25f};
};

// Orbit 控制器维护姿态。相机变化只影响图像，不触发几何版本更新。
class scene_camera {
    orbit_camera orbit_;
    camera_lens lens_;
    orbit_camera initial_orbit_;
    camera_lens initial_lens_;
public:
    explicit scene_camera(const scene_settings& initial)
        : orbit_(initial.eye, initial.target), lens_(initial.lens),
          initial_orbit_(orbit_), initial_lens_(lens_) {}

    void reset() { orbit_ = initial_orbit_; lens_ = initial_lens_; }

    const camera_lens& lens() const { return lens_; }
    bool set_lens(camera_lens next) {
        if (!next.valid()) return false;
        lens_ = next;
        return true;
    }
    math3d::vec3 position() const { return orbit_.position(); }
    math3d::vec3 target() const { return orbit_.target(); }
    void rotate(float dx, float dy) { orbit_.rotate(dx,dy); }
    void dolly(float amount) { orbit_.dolly(amount); }
    void pan(float dx, float dy, int logical_height) {
        orbit_.pan(dx,dy,math3d::radians(lens_.fov_degrees),logical_height);
    }
    camera_frame snapshot(int width, int height) const {
        return {position(), target(), orbit_.world_up(), lens_, width, height};
    }
};

struct scene_frame {
    camera_frame camera;
    world_sphere_light light;
    math3d::vec3 raster_ambient;
    std::uint64_t scene_revision = 0;
    // 几何或灯光变化时递增，单独编辑材质不影响 BVH。
    std::uint64_t geometry_revision = 0;
};
