#pragma once

#include "pbr_brdf.cuh"
#include "../gpu/cuda/random.cuh"

// 采样分支和混合 PDF 必须使用同一个镜面概率，否则路径权重会偏离采样分布
__device__ inline float pbr_specular_probability(float metallic){
    metallic = fminf(fmaxf(metallic, 0.0f), 1.0f);
    return 0.04f * (1.0f - metallic) + metallic;
}

// 按 GGX 法线分布采样一个微表面法线 H
__device__ inline vec3 sample_ggx_half_vector(
    const vec3& normal,
    float roughness,
    curandState* state
){
    const vec3 n = unit_vector(normal);
    roughness = fminf(fmaxf(roughness, 0.04f), 1.0f);

    const float alpha = roughness * roughness;
    const float alpha_squared = alpha * alpha;

    // 两个均匀随机数分别决定方位角和极角
    const float u1 = random_float(state);
    const float u2 = random_float(state);

    const float phi = 2.0f * pi * u1;

    // 反解 GGX 分布的累积分布函数，得到微表面法线的极角
    const float cos_theta = sqrtf(
        (1.0f - u2) /
        (1.0f + (alpha_squared - 1.0f) * u2)
    );
    const float sin_theta =
        sqrtf(fmaxf(0.0f, 1.0f - cos_theta * cos_theta));

    // 先在以表面法线为 Z 轴的局部坐标系里生成 H
    const vec3 local_h(
        sin_theta * cosf(phi),
        sin_theta * sinf(phi),
        cos_theta
    );

    // 构造局部坐标系的切线和副切线，再把 H 转到世界坐标
    const vec3 reference =
        (fabsf(n.z) < 0.999f)
            ? vec3(0.0f, 0.0f, 1.0f)
            : vec3(1.0f, 0.0f, 0.0f);

    const vec3 tangent = unit_vector(cross(reference, n));
    const vec3 bitangent = cross(n, tangent);

    return unit_vector(
        tangent * local_h.x +
        bitangent * local_h.y +
        n * local_h.z
    );
}

// GGX 半程向量 H 的概率密度：p(H) = D(H) * (N·H)
__device__ inline float ggx_half_vector_pdf(
    float n_dot_h,
    float roughness
){
    n_dot_h = fmaxf(n_dot_h, 0.0f);
    return ggx_distribution(n_dot_h, roughness) * n_dot_h;
}

// 将将半程向量 H 的概率密度转换为反射方向 L 的概率密度
__device__ inline float ggx_reflection_pdf(
    float n_dot_h,
    float v_dot_h,
    float roughness
){
    const float abs_v_dot_h = fabsf(v_dot_h);
    if(abs_v_dot_h <= 1e-6f){
        return 0.0f;
    }

    return ggx_half_vector_pdf(n_dot_h, roughness) /
           (4.0f * abs_v_dot_h);
}

__device__ inline float pbr_mixture_pdf(
    const vec3& normal,
    const vec3& view_direction,
    const vec3& light_direction,
    float metallic,
    float roughness
){
    const vec3 n = unit_vector(normal);
    const vec3 v = unit_vector(view_direction);
    const vec3 l = unit_vector(light_direction);

    const float n_dot_v = fmaxf(dot(n, v), 0.0f);
    const float n_dot_l = fmaxf(dot(n, l), 0.0f);
    if(n_dot_v <= 0.0f || n_dot_l <= 0.0f){
        return 0.0f;
    }

    const vec3 half_sum = v + l;
    if(half_sum.near_zero()){
        return 0.0f;
    }

    const vec3 h = unit_vector(half_sum);
    const float n_dot_h = fmaxf(dot(n, h), 0.0f);
    const float v_dot_h = fmaxf(dot(v, h), 0.0f);

    const float specular_probability = pbr_specular_probability(metallic);

    const float specular_pdf = ggx_reflection_pdf(n_dot_h, v_dot_h, roughness);
    const float diffuse_pdf = n_dot_l / pi;

    return specular_probability * specular_pdf +
           (1.0f - specular_probability) * diffuse_pdf;
}
