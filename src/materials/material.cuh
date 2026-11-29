#ifndef MATERIAL_CUH
#define MATERIAL_CUH

#include"../gpu/cuda/useful.cuh"

enum MaterialType{
    LAMBERTIAN = 0,
    METAL      = 1,
    DIELECTRIC = 2
};

struct material{
    MaterialType type;
    color albedo;
    float fuzz;
    float ir;

    __host__ __device__ material()
        : type(LAMBERTIAN), albedo(1.0f, 1.0f, 1.0f), fuzz(0.0f), ir(1.0f) {}
};

inline material make_lambertian(const color& a) {
    material m;
    m.type = LAMBERTIAN;
    m.albedo = a;
    return m;
}

inline material make_metal(const color& a, float f) {
    material m;
    m.type = METAL;
    m.albedo = a;
    m.fuzz = (f < 1.0f) ? f : 1.0f;
    return m;
}

inline material make_dielectric(float index_of_refraction) {
    material m;
    m.type = DIELECTRIC;
    m.ir = index_of_refraction;
    return m;
}

// Schlick 近似
__device__ inline float reflectance(float cosine, float ref_idx) {
    float r0 = (1.0f - ref_idx) / (1.0f + ref_idx);
    r0 = r0 * r0;
    return r0 + (1.0f - r0) * powf(1.0f - cosine, 5.0f);
}

// 统一入口
__device__ inline bool scatter(const material& mat,
                                const ray& r_in,
                                const hit_record& rec,
                                color& attenuation,
                                ray& scattered,
                                curandState* state){
    switch(mat.type){
        case LAMBERTIAN:{
            vec3 scatter_direction = rec.normal + random_unit_vector(state);
            // 捕捉退化的散射方向
            if (scatter_direction.near_zero()){
                scatter_direction = rec.normal;
            }
            scattered = ray(rec.p, scatter_direction);
            attenuation = mat.albedo;
            return true;
        }
        case METAL:{
            vec3 reflected = reflect(unit_vector(r_in.direction), rec.normal);
            scattered = ray(rec.p, reflected + mat.fuzz * random_unit_vector(state));
            attenuation = mat.albedo;
            return dot(scattered.direction, rec.normal) > 0.0f;
        }
        case DIELECTRIC:{
            attenuation = color(1.0f, 1.0f, 1.0f);
            float refraction_ratio = rec.front_face ? (1.0f / mat.ir) : mat.ir;

            vec3 unit_direction = unit_vector(r_in.direction);
            float cos_theta = fminf(dot(-unit_direction, rec.normal), 1.0f);
            float sin_theta = sqrtf(1.0f - cos_theta * cos_theta);

            bool cannot_refract = refraction_ratio * sin_theta > 1.0f;
            vec3 direction;

            if (cannot_refract || reflectance(cos_theta, refraction_ratio) > random_float(state)){
                direction = reflect(unit_direction, rec.normal);
            }
            else{
                direction = refract(unit_direction, rec.normal, refraction_ratio);
            }

            scattered = ray(rec.p, direction);
            return true;
        }
    }
    return false;
}
#endif