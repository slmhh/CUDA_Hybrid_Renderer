#pragma once

#include "surface.cuh"
#include "pbr_sampling.cuh"

// Schlick 近似
__device__ inline float reflectance(float cosine,float ref_idx){
    float r0 = (1.0f - ref_idx) / (1.0f + ref_idx);
    r0 = r0 * r0;
    return r0 + (1.0f - r0) * powf(1.0f - cosine,5.0f);
}

// PBR 分支使用当前顶点已解析的参数，其他材质忽略 surface
__device__ inline bool scatter(const material& mat,
                                const surface_parameters& surface,
                                const ray& r_in,
                                const hit_record& rec,
                                color& attenuation,
                                ray& scattered,
                                float& scattering_pdf,
                                curandState* state){
    scattering_pdf = 0.0f;
    switch(mat.type){
        case LAMBERTIAN:{
            vec3 scatter_direction = rec.normal + random_unit_vector(state);
            // 捕捉退化的散射方向
            if(scatter_direction.near_zero()){
                scatter_direction = rec.normal;
            }
            // 漫反射不能穿到真实几何表面的下方
            if(dot(rec.geometric_normal,scatter_direction) <= 0.0f){
                return false;
            }
            scattered = ray(rec.p,scatter_direction);

            const vec3 outgoing = unit_vector(scattered.direction);
            const float n_dot_l = fmaxf(dot(unit_vector(rec.normal),outgoing),0.0f);

            scattering_pdf = n_dot_l / pi;

            color surface_color = mat.albedo;
            if(mat.use_image_texture){
                surface_color = sample_base_color(mat,rec.uv.x,rec.uv.y);
            }
            else if(mat.use_uv_checker){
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
            vec3 reflected = reflect(unit_vector(r_in.direction),rec.normal);
            scattered = ray(rec.p,reflected + mat.fuzz * random_unit_vector(state));
            attenuation = mat.albedo;
            return dot(scattered.direction,rec.normal) > 0.0f &&
                   dot(scattered.direction,rec.geometric_normal) > 0.0f;
        }
        case DIELECTRIC:{
            attenuation = color(1.0f,1.0f,1.0f);
            float refraction_ratio = rec.front_face ? (1.0f / mat.ir) : mat.ir;

            vec3 unit_direction = unit_vector(r_in.direction);
            float cos_theta = fminf(dot(-unit_direction,rec.normal),1.0f);
            float sin_theta = sqrtf(1.0f - cos_theta * cos_theta);

            bool cannot_refract = refraction_ratio * sin_theta > 1.0f;
            vec3 direction;

            if(cannot_refract || reflectance(cos_theta,refraction_ratio) > random_float(state)){
                direction = reflect(unit_direction,rec.normal);
            }
            else{
                direction = refract(unit_direction,rec.normal,refraction_ratio);
            }

            scattered = ray(rec.p,direction);
            return true;
        }
        case PBR:{
            const color& base_color = surface.base_color;
            const float metallic = surface.metallic;
            const float roughness = surface.roughness;
            const vec3 normal = unit_vector(rec.normal);
            const vec3 view_direction = unit_vector(-r_in.direction);

            // 用金属度在镜面采样和漫反射采样之间分配概率
            const float specular_probability =
                pbr_specular_probability(metallic);

            vec3 light_direction;

            if(random_float(state) < specular_probability){
                // 先按 GGX 采样半程向量 H，再把入射方向反射成 L
                const vec3 half_vector =
                    sample_ggx_half_vector(normal,roughness,state);

                light_direction = unit_vector(
                    reflect(-view_direction,half_vector)
                );
            }
            else{
                // normal + 随机球面方向产生余弦加权的半球采样
                vec3 diffuse_direction =
                    normal + random_unit_vector(state);

                if(diffuse_direction.near_zero()){
                    diffuse_direction = normal;
                }

                light_direction = unit_vector(diffuse_direction);
            }

            const float n_dot_l = fmaxf(dot(normal,light_direction),0.0f);

            // 着色法线决定 BRDF，几何法线限制不透明反射的合法半球
            if(n_dot_l <= 0.0f || dot(rec.geometric_normal,light_direction) <= 0.0f){
                return false;
            }

            const vec3 half_sum = view_direction + light_direction;
            if(half_sum.near_zero()){
                return false;
            }

            const float total_pdf = pbr_mixture_pdf(
                normal,
                view_direction,
                light_direction,
                metallic,
                roughness
            );

            if(total_pdf <= 1e-8f){
                return false;
            }

            scattering_pdf = total_pdf;

            const color brdf = cook_torrance_brdf(
                normal,
                view_direction,
                light_direction,
                base_color,
                metallic,
                roughness
            );

            // 蒙特卡洛路径权重
            attenuation = brdf * (n_dot_l / total_pdf);
            scattered = ray(rec.p,light_direction);
            return true;
        }
    }
    return false;
}
