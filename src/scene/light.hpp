#pragma once

#include "../core/math3d.hpp"

enum class light_type { sphere };

// 线性 RGB。intensity 表示球面向外发射的辐亮度倍率，半径使用局部单位。
struct light_properties {
    light_type type = light_type::sphere;
    math3d::vec3 color{1, 1, 1};
    float intensity = 4.0f;
    float radius = 0.6f;

    bool valid() const {
        const auto channel = [&](float c) { return c >= 0 && std::isfinite(c * intensity); };
        return type == light_type::sphere && std::isfinite(radius) && radius > 0 &&
               std::isfinite(intensity) && intensity >= 0 &&
               channel(color.x) && channel(color.y) && channel(color.z);
    }
};

// 两个后端共同使用的世界空间参数。radius == 0 表示没有启用的灯。
struct world_sphere_light {
    math3d::vec3 center{};
    float radius = 0;
    math3d::vec3 emission{};

    bool enabled() const { return radius > 0; }

    // 均匀漫射球从任意方向的投影都是面积为 πR² 的圆盘。
    math3d::vec3 point_intensity() const {
        constexpr float pi_value = 3.14159265358979323846f;
        return emission * (pi_value * radius * radius);
    }
};

// 从世界变换矩阵提取单位球体的世界半径
inline bool extract_sphere_radius(
    const math3d::mat4& world,
    float& radius
){
    const math3d::mat3 linear = math3d::linear_part(world);

    const auto x = linear.column(0);
    const auto y = linear.column(1);
    const auto z = linear.column(2);

    const float sx = math3d::length(x);
    const float sy = math3d::length(y);
    const float sz = math3d::length(z);

    if(!std::isfinite(sx) ||
        !std::isfinite(sy) ||
        !std::isfinite(sz) ||
        sx <= 0.0f ||
        sy <= 0.0f ||
        sz <= 0.0f){
        return false;
    }

    constexpr float epsilon = 1e-4f;

    const float max_scale = std::max({sx,sy,sz});

    if(std::fabs(sx - sy) > epsilon * max_scale ||
        std::fabs(sx - sz) > epsilon * max_scale ||
        std::fabs(sy - sz) > epsilon * max_scale){
        return false;
    }

    const auto nx = x / sx;
    const auto ny = y / sy;
    const auto nz = z / sz;

    if(std::fabs(math3d::dot(nx,ny)) > epsilon ||
        std::fabs(math3d::dot(nx,nz)) > epsilon ||
        std::fabs(math3d::dot(ny,nz)) > epsilon){
        return false;
    }
    radius = sx;

    return true;
}
