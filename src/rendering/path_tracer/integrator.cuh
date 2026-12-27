#pragma once

#include "../../geometry/hittable_list.cuh"
#include "../../gpu/cuda/useful.cuh"
#include "../../materials/scatter.cuh"
#include "color.cuh"
#include "light.cuh"

// 只计算当前 PBR 顶点的直接光，不含路径吞吐量
__device__ inline color estimate_direct_light(
    const hittable_list& world,
    const sphere_light& light,
    const surface_parameters& surface,
    const hit_record& rec,
    const vec3& to_viewer,
    bool can_continue,
    curandState* state
) {
    const light_sample sample = sample_sphere_area_light(light,rec.p,state);
    const vec3 normal = unit_vector(rec.normal);
    const float n_dot_l = dot(normal,sample.direction);
    if(!sample.valid || !(sample.pdf_solid_angle > 0.0f) || !(n_dot_l > 0.0f)){
        return color(0, 0, 0);
    }

    ray shadow;
    interval segment;
    hit_record blocker;
    if(!make_shadow_ray(rec,sample,shadow,segment) ||
        hit(world,shadow,segment,blocker)) {
        return color(0,0,0);
    }

    const color& base_color = surface.base_color;
    const float metallic = surface.metallic;
    const float roughness = surface.roughness;
    const vec3 view = unit_vector(to_viewer);

    const color brdf = cook_torrance_brdf(
        normal,view,sample.direction,base_color,metallic,roughness
    );

    // 最后一跳只有光源采样这一种估计，权重为 1
    float weight = 1.0f;
    if (can_continue){
        const float bsdf_pdf = pbr_mixture_pdf(
            normal,view,sample.direction,metallic,roughness
        );
        // 与 scatter 中 PBR 分支的最低有效 PDF 保持一致
        if(bsdf_pdf > 1e-8f){
            weight = power_heuristic(sample.pdf_solid_angle,bsdf_pdf);
        }
    }
    return sample.radiance * brdf * (n_dot_l * weight / sample.pdf_solid_angle);
}

// 沿一条给定射线积分光照。depth 包含初始射线的求交，返回单个样本的线性 HDR 颜色。
// world 借用场景显存，state 由调用线程持有，跨样本连续推进，积分器不重新播种。
__device__ inline color trace_path(
    const ray& r_in,
    const hittable_list& world,
    const sphere_light& area_light,
    int depth,
    curandState* state,
    interval primary_interval = interval(eps,infinity)
){
    ray r = r_in;
    color throughput(1.0f, 1.0f, 1.0f); // 到达当前顶点前，沿途散射权重的乘积
    color radiance(0.0f,0.0f,0.0f);    // 这条路径已累计的线性 HDR 辐亮度

    // 仅保留上一跳信息，命中发光表面时用于计算 MIS 的互补权重。
    point3 previous_scattering_point(0.0f, 0.0f, 0.0f);
    float previous_scattering_pdf = 0.0f;
    bool previous_bounce_was_pbr = false;

    for(int d = 0;d < depth;d++){
        hit_record rec;
        // 相机裁剪只限制主射线。反弹射线仍可命中视锥外的几何。
        if(!hit(world,r,d == 0 ? primary_interval : interval(eps,infinity),rec)){
            vec3 unit_direction = unit_vector(r.direction);
            float a = 0.5f * (unit_direction.y + 1.0f);
            color sky = (1.0f - a) * color(1.0f, 1.0f, 1.0f) + a * color(0.5f, 0.7f, 1.0f);
            return radiance + throughput * sky;
        }

        ray scattered;
        color attenuation;
        const material& hit_material = world.materials[rec.material_index];

        float emission_weight = 1.0f;

        // 若上一跳来自 PBR，使用 MIS 降低“BRDF 命中光源”这条路径的权重
        if(d > 0 &&
            previous_bounce_was_pbr &&
            hit_material.emission.length_squared() > 0.0f){
            const float light_pdf = sphere_area_light_pdf(
                area_light,
                previous_scattering_point,
                rec.p
            );

            // 这是上一跳的 BSDF 样本，即使当前是最后一跳也要保留互补权重。
            emission_weight = power_heuristic(previous_scattering_pdf,light_pdf);
        }

        radiance += throughput * hit_material.emission * emission_weight;

        // depth 限制可查询的路径顶点数，最后一个顶点仍累加自发光和直接光
        const bool can_continue = d + 1 < depth;
        // 每次命中最多解析一次 PBR 贴图
        surface_parameters surface;
        if(hit_material.type == PBR){
            surface = resolve_pbr_surface(hit_material,rec);
            radiance += throughput * estimate_direct_light(
                world,area_light,surface,rec,-r.direction,can_continue,state
            );
        }

        // 没有下一次求交就不再采样 BSDF
        if(!can_continue){
            return radiance;
        }

        float scattering_pdf = 0.0f;
        if(!scatter(
                hit_material,
                surface,
                r,
                rec,
                attenuation,
                scattered,
                scattering_pdf,
                state
            )){
            return radiance;
        }

        previous_scattering_point = rec.p;
        previous_scattering_pdf = scattering_pdf;
        previous_bounce_was_pbr = (hit_material.type == PBR);

        throughput = throughput * attenuation;
        r = scattered;

        // 俄罗斯轮盘赌算法
        float p = fmaxf(throughput.x,fmaxf(throughput.y,throughput.z));
        if(d > 10 && p < 0.05f){
            if(random_float(state) > p){
                return radiance;
            }
            throughput = throughput / p;
        }
    }
    return radiance;
}
