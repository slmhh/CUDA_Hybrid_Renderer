#ifndef LIGHT_CUH
#define LIGHT_CUH

#include "../../gpu/cuda/useful.cuh"
#include "../../geometry/hitrecord.cuh"
#include "../../geometry/interval.cuh"
#include "color.cuh"


__host__ __device__ inline float power_heuristic(float pdf,float other_pdf){
    if(pdf <= 0.0f){
        return 0.0f;
    }
    if(other_pdf <= 0.0f){
        return 1.0f;        
    }
    const float scale = fmaxf(pdf,other_pdf);
    const float a = pdf / scale;
    const float b = other_pdf / scale;
    return a * a / (a * a + b * b);
}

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
    point3 position; // 球面上的实际采样点
    vec3 direction;
    color radiance;
    float distance;
    float pdf_solid_angle;
    bool valid;

    __host__ __device__ light_sample():
        position(0.0f,0.0f,0.0f),
        direction(0.0f,0.0f,0.0f),
        radiance(0.0f,0.0f,0.0f),
        distance(0.0f),
        pdf_solid_angle(0.0f),
        valid(false){}
};

// 仅用于不透明反射的可见性查询
__device__ inline bool make_shadow_ray(
    const hit_record& rec,
    const light_sample& sample,
    ray& shadow,
    interval& segment
) {
    if(!sample.valid || dot(rec.geometric_normal, sample.direction) <= 0.0f){
        return false;
    }

    // 偏移后必须重新连接同一个采样点
    const point3 origin = rec.p + eps * rec.geometric_normal;
    const vec3 delta = sample.position - origin;
    const float length = delta.length();
    if(!(length > eps)){
        return false;
    }
    shadow = ray(origin,delta / length);
    // 起点已经偏移，终点留出容差，避免把球灯自身当成遮挡物。
    segment = interval(0.0f, length - eps);
    return true;
}

// 从球面上均匀取点，并计算该样本对应的立体角 PDF。
__device__ inline light_sample sample_sphere_area_light(
    const sphere_light& light,
    const point3& reference,
    curandState* state
){
    light_sample result;
    if(light.radius <= 0.0f){
        return result;
    }

    const float z = 2.0f * random_float(state) - 1.0f;
    const float phi = 2.0f * pi * random_float(state);
    const float rho = sqrtf(fmaxf(0.0f, 1.0f - z * z));
    const vec3 light_normal(rho * cosf(phi), rho * sinf(phi), z);
    const point3 light_point = light.center + light.radius * light_normal;

    const vec3 to_light = light_point - reference;
    const float distance_squared = to_light.length_squared();

    if(distance_squared <= 4.0f * eps * eps){
        return result;
    }

    const float distance = sqrtf(distance_squared);
    const vec3 direction = to_light / distance;

    const float cos_light = dot(light_normal,-direction);
    if(cos_light <= 0.0f){
        return result;
    }

    const float area = 4.0f * pi * light.radius * light.radius;

    result.position = light_point;
    result.direction = direction;
    result.radiance = light.emission;
    result.distance = distance;
    result.pdf_solid_angle = distance_squared / (area * cos_light);
    result.valid = true;

    return result;
}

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

    if (distance_squared <= 4.0f * eps * eps) {
        return 0.0f;
    }

    const float distance = sqrtf(distance_squared);
    const vec3 direction = to_light / distance;

    // 求球面命中点的外法线，并检查它是否朝向 reference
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
