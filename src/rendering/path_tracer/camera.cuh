#ifndef CAMERA_CUH
#define CAMERA_CUH

#include"../../gpu/cuda/useful.cuh"
#include"../../geometry/hittable_list.cuh"
#include"light.cuh"
#include<iostream>


struct camera{
    float aspect_ratio     = 16.0 / 9.0;   // 图片长宽比
    int image_width         = 400;          // 图片宽度
    int samples_per_pixel   = 10;           // 每个像素采样次数
    int max_depth           = 10;           // 光线最多散射次数（递归最大深度）
    float vfov     = 90;               // 垂直视角(视场)
    point3 lookfrom = point3(0,0,-1);   // 相机查看的位置  
    point3 lookat   = point3(0,0,0);    // 相机正在看的点
    point3 vup      = point3(0,1,0);    // 相机相对的“向上”方向
    int     image_height;   // 图片高度
    point3  camera_center;  // 相机中心
    vec3    pixel00_loc;    // 视图原点
    vec3    pixel_delta_u;  // 像素水平的增量向量
    vec3    pixel_delta_v;  // 像素垂直的增量向量
    vec3    u,v,w;          // 相机坐标系的基向量
    vec3   defocus_disk_u;  // 失焦盘的水平半径
    vec3   defocus_disk_v;  // 失焦盘的垂直半径

    float defocus_angle = 0; // 通过每个像素的光线的变化角度
    float focus_dist = 10;    // 从相机观察点到完美对焦平面的距离

    camera(){};
    camera(float _aspect_ratio,int _image_width,int _samples_pre_pixel = 10,int _max_depth = 10,float _vfov = 90): 
        aspect_ratio(_aspect_ratio),
        image_width(_image_width),
        samples_per_pixel(_samples_pre_pixel),
        max_depth(_max_depth),
        vfov(_vfov){};

    void initialize(){
        // 通过宽度和长宽比计算图片高度，并保证高度至少为1
        image_height = static_cast<int>(image_width / aspect_ratio);
        image_height = (image_height < 1) ? 1 : image_height;
        camera_center = lookfrom;
        // 确定视口尺寸 
        // float focal_length = (lookfrom - lookat).length();
        float theta = degrees_to_radians(vfov);
        float h = tanf(theta / 2);
        
        // 相机参数初始化
        // float viewport_height = 2 * h * focal_length;
        float viewport_height = 2 * h * focus_dist;
        float viewport_width = viewport_height * (static_cast<float>(image_width) / image_height);
        // 计算相机坐标系u,v,w 单位基向量
        w = unit_vector(lookfrom - lookat);
        u = unit_vector(cross(vup,w));
        v = cross(w,u);
        // 计算水平和垂直视口边缘上的向量
        vec3 viewport_u = viewport_width * u;
        vec3 viewport_v = viewport_height * -v;
        // 计算从像素到像素之间的水平和垂直的增量向量
        pixel_delta_u = viewport_u / image_width;
        pixel_delta_v = viewport_v / image_height;
        // 计算左上角像素的位置
        vec3 viewport_upper_left = camera_center - viewport_u / 2 - viewport_v / 2 - (focus_dist * w);
        pixel00_loc = viewport_upper_left + 0.5 * (pixel_delta_u + pixel_delta_v);
        // 计算相机失焦盘的基向量。
        float defocus_radius = focus_dist * tanf(degrees_to_radians(defocus_angle / 2));
        defocus_disk_u = u * defocus_radius;
        defocus_disk_v = v * defocus_radius;
    }

    
    __device__ ray get_ray(int i,int j,curandState* state) const {
        // 返回(i,j)像素的一个随机采样，起源于相机的失焦盘。
        vec3 pixel_center = pixel00_loc + (i * pixel_delta_u) + (j * pixel_delta_v);
        vec3 pixel_sample = pixel_center + pixel_sample_square(state);
        // vec3 ray_origin = camera_center;
        vec3 ray_origin = (defocus_angle <= 0) ? camera_center : defocus_disk_sample(state);
        vec3 ray_direction = pixel_sample - ray_origin;
        return ray(ray_origin,ray_direction);
    }
    __device__ vec3 pixel_sample_square(curandState* state) const {
        // 返回原像素周围的一个随机偏移
        float px = -0.5 + random_float(state);
        float py = -0.5 + random_float(state);
        return (px * pixel_delta_u) + (py * pixel_delta_v);
    }
    __device__ point3 defocus_disk_sample(curandState* state) const {
        // 返回相机失焦盘中的一个随机点。
        point3 p = random_in_unit_disk(state);
        return camera_center + (p.x * defocus_disk_u) + (p.y * defocus_disk_v);
    }
    
    __device__ color ray_color(
        const ray& r_in, 
        const hittable_list& world,
        const sphere_light& area_light,
        int depth, 
        curandState* state
    ){
        ray r = r_in;
        color accumulated(1.0,1.0,1.0);
        color radiance(0.0f,0.0f,0.0f);
        
        point3 previous_scattering_point(0.0f, 0.0f, 0.0f);
        float previous_scattering_pdf = 0.0f;
        bool previous_bounce_was_pbr = false;

        for(int d = 0;d < depth;d++){
            hit_record rec;
            if(!hit(world,r,interval(eps,infinity),rec)){
                vec3 unit_direction = unit_vector(r.direction);
                float a = 0.5f * (unit_direction.y + 1.0f);
                color sky = (1.0f - a) * color(1.0f, 1.0f, 1.0f) + a * color(0.5f, 0.7f, 1.0f);
                return radiance + accumulated * sky;
            }

            ray scattered;
            color attenuation;
            const material& hit_material = world.materials[rec.material_index];
            
            float emission_weight = 1.0f;

            // 若上一跳来自 PBR，使用 MIS 降低“BRDF 命中光源”这条路径的权重。
            if (d > 0 &&
                previous_bounce_was_pbr &&
                hit_material.emission.length_squared() > 0.0f) {
                const float light_pdf = sphere_area_light_pdf(
                    area_light,
                    previous_scattering_point,
                    rec.p
                );

                const float bsdf_pdf = previous_scattering_pdf;
                const float bsdf_pdf_squared = bsdf_pdf * bsdf_pdf;
                const float light_pdf_squared = light_pdf * light_pdf;
                const float weight_sum = bsdf_pdf_squared + light_pdf_squared;

                if (weight_sum > 1e-12f) {
                    emission_weight = bsdf_pdf_squared / weight_sum;
                }
            }

            radiance += accumulated * hit_material.emission * emission_weight;
            
            if (hit_material.type == PBR) {
            color base_color;
            float metallic;
            float roughness;

            get_pbr_surface_parameters(
                hit_material,
                rec,
                base_color,
                metallic,
                roughness
            );

            const vec3 normal = unit_vector(rec.normal);
            const vec3 view_direction = unit_vector(-r.direction);
            const light_sample sampled_light =
                sample_sphere_area_light(area_light, rec.p, state);

            if (sampled_light.valid &&
                sampled_light.distance > 2.0f * eps) {
                const float n_dot_l =
                    fmaxf(dot(normal, sampled_light.direction), 0.0f);

                if (n_dot_l > 0.0f) {
                    // 从表面稍微移开起点，避免阴影光线立即命中当前表面。
                    const ray shadow_ray(
                        rec.p + eps * normal,
                        sampled_light.direction
                    );

                    hit_record blocker;
                    const bool occluded = hit(
                        world,
                        shadow_ray,
                        interval(eps, sampled_light.distance - eps),
                        blocker
                    );

                    if (!occluded && sampled_light.pdf_solid_angle > 1e-8f) {
                        const color brdf = cook_torrance_brdf(
                            normal,
                            view_direction,
                            sampled_light.direction,
                            base_color,
                            metallic,
                            roughness
                        );

                        const float bsdf_pdf = pbr_mixture_pdf(
                            normal,
                            view_direction,
                            sampled_light.direction,
                            metallic,
                            roughness
                        );

                        const float light_pdf_squared =
                            sampled_light.pdf_solid_angle *
                            sampled_light.pdf_solid_angle;
                        const float bsdf_pdf_squared = bsdf_pdf * bsdf_pdf;
                        const float weight_sum =
                            light_pdf_squared + bsdf_pdf_squared;

                        const float light_weight =
                            weight_sum > 1e-12f
                                ? light_pdf_squared / weight_sum
                                : 1.0f;

                        const color direct_light =
                            sampled_light.radiance *
                            brdf *
                            (n_dot_l * light_weight /
                            sampled_light.pdf_solid_angle);

                        radiance += accumulated * direct_light;
                    }
                }
            }
        }

            float scattering_pdf = 0.0f;
            if (!scatter(
                    hit_material,
                    r,
                    rec,
                    attenuation,
                    scattered,
                    scattering_pdf,
                    state
                )) {
                return radiance;
            }

            previous_scattering_point = rec.p;
            previous_scattering_pdf = scattering_pdf;
            previous_bounce_was_pbr = (hit_material.type == PBR);

            accumulated = accumulated * attenuation;
            r = scattered;

            // 俄罗斯轮盘赌算法
            float p = fmaxf(accumulated.x,fmaxf(accumulated.y,accumulated.z));
            if(d > 10 && p < 0.05f){ // 前10次不执行，避免噪点出现过早
                if(random_float(state) > p){
                    return radiance;
                }
                accumulated = accumulated / p;
            }
        }
        return radiance;
    }
};

#endif