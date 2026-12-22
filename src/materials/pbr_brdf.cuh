#pragma once

#include "../gpu/cuda/useful.cuh"
#include "../rendering/path_tracer/color.cuh"

// GGX 法线分布函数
__device__ inline float ggx_distribution(
    float n_dot_h,
    float roughness
){
    n_dot_h = fminf(fmaxf(n_dot_h, 0.0f), 1.0f);
    roughness = fminf(fmaxf(roughness, 0.04f), 1.0f);

    const float alpha = roughness * roughness;
    const float alpha_squared = alpha * alpha;

    const float n_dot_h_squared = n_dot_h * n_dot_h;
    const float denominator = n_dot_h_squared * (alpha_squared - 1.0f) + 1.0f;

    constexpr float pi = 3.141592653589f;
    return alpha_squared / (pi * denominator * denominator);
}

// Schlick Fresnel 近似
__device__ inline color fresnel_schlick(
    float cos_theta,
    const color& f0
){
    cos_theta = fminf(fmaxf(cos_theta,0.0f),1.0f);

    const float one_minus_cosine = 1.0f - cos_theta;
    const float factor = one_minus_cosine * one_minus_cosine * one_minus_cosine * one_minus_cosine * one_minus_cosine;

    return f0 + (color(1.0f,1.0f,1.0f) - f0) * factor;
}

// 单个方向上的 GGX-Smith 几何可见性
__device__ inline float ggx_smith_g1(
    float n_dot_direction,
    float roughness
){
    n_dot_direction = fminf(fmaxf(n_dot_direction,0.0f),1.0f);
    roughness = fminf(fmaxf(roughness,0.04f),1.0f);

    const float alpha = roughness * roughness;
    const float alpha_squared = alpha * alpha;
    const float n_dot_direction_squared = n_dot_direction * n_dot_direction;

    const float root = sqrtf(
        alpha_squared +
        (1.0f - alpha_squared) * n_dot_direction_squared
    );

    const float denominator = n_dot_direction + root;
    return denominator > 0.0f
        ? (2.0f * n_dot_direction) / denominator
        : 0.0f;
}

__device__ inline float ggx_geometry_smith(
    float n_dot_v,
    float n_dot_l,
    float roughness
){
    return ggx_smith_g1(n_dot_v,roughness) * ggx_smith_g1(n_dot_l,roughness);
}

// Cook–Torrance 微表面 BRDF
__device__ inline color cook_torrance_brdf(
    const vec3& normal,
    const vec3& view_direction,
    const vec3& light_direction,
    const color& base_color,
    float metallic,
    float roughness
){
    const vec3 n = unit_vector(normal);
    const vec3 v = unit_vector(view_direction);
    const vec3 l = unit_vector(light_direction);

    const vec3 half_sum = v + l;
    if(half_sum.near_zero()){
        return color(0.0f,0.0f,0.0f);
    }
    const vec3 h = unit_vector(half_sum);

    const float n_dot_v = fmaxf(dot(n, v), 0.0f);
    const float n_dot_l = fmaxf(dot(n, l), 0.0f);
    const float n_dot_h = fmaxf(dot(n, h), 0.0f);
    const float v_dot_h = fmaxf(dot(v, h), 0.0f);

    if(n_dot_v <= 0.0f || n_dot_l <= 0.0f){
        return color(0.0f,0.0f,0.0f);
    }

    metallic = fminf(fmaxf(metallic, 0.0f), 1.0f);
    roughness = fminf(fmaxf(roughness, 0.04f), 1.0f);

    const color dielectric_f0(0.04f,0.04f,0.04f);
    const color f0 = (1.0f - metallic) * dielectric_f0 + metallic * base_color;

    const color fresnel = fresnel_schlick(v_dot_h,f0);
    const float distribution = ggx_distribution(n_dot_h, roughness);
    const float geometry =
        ggx_geometry_smith(n_dot_v, n_dot_l, roughness);

    constexpr float pi = 3.1415926535897932385f;
    const float specular_denominator = 4.0f * n_dot_v * n_dot_l;

    const color specular = fresnel * (distribution * geometry / specular_denominator);
    const color diffuse = (color(1.0f, 1.0f, 1.0f) - fresnel) * base_color * ((1.0f - metallic) / pi);

    return diffuse + specular;
}
