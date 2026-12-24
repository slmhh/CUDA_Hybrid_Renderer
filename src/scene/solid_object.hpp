#pragma once

#include "../core/math3d.hpp"

// 光栅化与 CUDA 共用的场景参数，不持有图形资源
enum class solid_type{
    plane,
    sphere
};


struct solid_properties{
    solid_type type = solid_type::sphere;

    math3d::vec3 base_color{
        1.0f,1.0f,1.0f
    };

    float roughness = 0.5f;
    float metallic = 0.0f;
};

struct solid_object{
    solid_type type;

    math3d::vec3 position;  // 世界空间位置
    math3d::vec3 scale;     // 缩放比例

    math3d::vec3 base_color; // 线性RGB 基础颜色
    float roughness;        // 粗糙度
    float metallic;         // 金属度
};
