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
    bool use_uv_checker;    // 是否启用棋盘格
    float checker_scale;    // UV 每个方向分成多少格
    color checker_color_a;
    color checker_color_b;  // 两种交替出现的颜色

    __host__ __device__ material()
        : type(LAMBERTIAN), 
        albedo(1.0f, 1.0f, 1.0f),
        fuzz(0.0f),
        ir(1.0f),
        use_uv_checker(false),
        checker_scale(8.0f),
        checker_color_a(1.0f,1.0f,1.0f),
        checker_color_b(0.1f,0.1f,0.1f) {}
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

inline material make_uv_checker_lambertian(const color& color_a,const color& color_b,float scale){
    material m;
    m.type = LAMBERTIAN;
    m.albedo = color(1.0f,1.0f,1.0f);
    m.use_uv_checker = true;
    m.checker_scale  = (scale > 0.0f) ? scale : 1.0f;
    m.checker_color_a = color_a;
    m.checker_color_b = color_b;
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
            
            color surface_color = mat.albedo;
            if(mat.use_uv_checker){
                // 把UV 坐标转换为编号
                const int u_cell = static_cast<int>(floorf(rec.uv.x * mat.checker_scale));
                const int v_cell = static_cast<int>(floorf(rec.uv.y * mat.checker_scale));
                
                // 交替取颜色
                surface_color = ((u_cell + v_cell) & 1) ? mat.checker_color_a : mat.checker_color_b;
            }
            attenuation = surface_color;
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