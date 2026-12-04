#ifndef LIGHT_CUH
#define LIGHT_CUH

#include "../../gpu/cuda/useful.cuh"

struct sphere_light{
    point3 center;
    float radius;
    color emission;

    __host__ __device__ sphere_light() :
        center(0.0f,0.0f,0.0f),
        radius(0.0f),
        emission(0.0f,0.0f,0.0f){}
    
    __host__ __device__ sphere_light(
        const point3& center_,
        float radius_,
        const color& emission_
    ):  center(center_),
        radius(radius_),
        emission(emission_){}
};

// 从着色点看向光源的一次采样结果
struct light_sample{
    vec3 direction;
    color radiance;
    float distance;
    float pdf_solid_angle;
    bool valid;

    __host__ __device__ light_sample():
        direction(0.0f,0.0f,0.0f),
        radiance(0.0f,0.0f,0.0f),
        distance(0.0f),
        pdf_solid_angle(0.0f),
        valid(false){}
};

// 从球面上均匀取点，并计算该样本对于的立体角 PDF
__device__ inline light_sample sample_sphere_area_light(
    const sphere_light& light,
    const point3& reference,
    curandState* state
){
    light_sample result;
    if(light.radius <= 0.0f){
        return result;
    }

    const vec3 light_normal = random_unit_vector(state);
    const point3 light_point = light.center + light.radius * light_normal;

    const vec3 to_light = light_point - reference;
    const float distance_squared = to_light.length_squared();

    if(distance_squared <= eps * eps){
        return result;
    }

    const float distance = sqrtf(distance_squared);
    const vec3 direction = to_light / distance;

    const float cos_light = dot(light_normal,-direction);
    if(cos_light <= 0.0f){
        return result;
    }

    const float area = 4.0f * pi * light.radius * light.radius;

    result.direction = direction;
    result.radiance = light.emission;
    result.distance = distance;
    result.pdf_solid_angle = distance_squared / (area * cos_light);
    result.valid = true;

    return result;
}

// 已知球面上的光源点，计算从 reference 看向该点的立体角 PDF。
__device__ inline float sphere_area_light_pdf(
    const sphere_light& light,
    const point3& reference,
    const point3& light_point
) {
    if (light.radius <= 0.0f) {
        return 0.0f;
    }

    const vec3 to_light = light_point - reference;
    const float distance_squared = to_light.length_squared();

    if (distance_squared <= eps * eps) {
        return 0.0f;
    }

    const float distance = sqrtf(distance_squared);
    const vec3 direction = to_light / distance;

    // 求球面命中点的外法线，并检查它是否朝向 reference。
    const vec3 light_normal =
        (light_point - light.center) / light.radius;
    const float cos_light = dot(light_normal, -direction);

    if (cos_light <= 0.0f) {
        return 0.0f;
    }

    const float area = 4.0f * pi * light.radius * light.radius;
    return distance_squared / (area * cos_light);
}
#endif