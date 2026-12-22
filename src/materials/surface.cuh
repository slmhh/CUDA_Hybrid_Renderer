#pragma once

#include "texture_sampling.cuh"
#include "../geometry/hitrecord.cuh"

// 一个路径顶点的线性颜色和标量参数
struct surface_parameters{
    color base_color;
    float metallic = 0.0f;
    float roughness = 1.0f;
};

// 只为 PBR 命中解析贴图
__device__ inline surface_parameters resolve_pbr_surface(
    const material& mat,const hit_record& rec
){
    const float u = rec.uv.x;
    const float v = rec.uv.y;
    surface_parameters surface;
    surface.base_color = sample_base_color(mat,u,v);
    surface.metallic = fminf(
        fmaxf(sample_data_texture(
            mat.metallic_pixels,
            mat.metallic_width,
            mat.metallic_height,
            u,v,mat.metallic
        ),0.0f),
        1.0f
    );

    surface.roughness = fminf(
        fmaxf(sample_data_texture(
            mat.roughness_pixels,
            mat.roughness_width,
            mat.roughness_height,
            u,v,mat.roughness
        ),0.04f),
        1.0f
    );
    return surface;
}
