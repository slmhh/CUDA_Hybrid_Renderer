#ifndef MATERIAL_CUH
#define MATERIAL_CUH

#include"../gpu/cuda/useful.cuh"
#include "../geometry/hitrecord.cuh"
#include "../rendering/path_tracer/color.cuh"
#include "../rendering/color_space.cuh"

enum MaterialType{
    LAMBERTIAN = 0,
    METAL      = 1,
    DIELECTRIC = 2,
    PBR        = 3
};

struct material{
    MaterialType type;
    color albedo;
    color emission;         // 材质表面向外发出的辐射亮度；黑色表示不发光
    float fuzz;
    float ir;
    float metallic;         // 金属度：0 表示非金属，1 表示金属
    float roughness;        // 粗糙度：越小反射越清晰，越大反射越模糊
    bool use_uv_checker;    // 是否启用棋盘格
    float checker_scale;    // UV 每个方向分成多少格
    color checker_color_a;
    color checker_color_b;  // 两种交替出现的颜色
    bool use_image_texture;
    const unsigned char* image_pixels; // RGB像素数据
    int image_width;
    int image_height;

    const unsigned char* roughness_pixels;
    int roughness_width;
    int roughness_height;

    const unsigned char* metallic_pixels;
    int metallic_width;
    int metallic_height;


    __host__ __device__ material()
        : type(LAMBERTIAN), 
        albedo(1.0f, 1.0f, 1.0f),
        emission(0.0f,0.0f,0.0f),
        fuzz(0.0f),
        ir(1.0f),
        metallic(0.0f),
        roughness(1.0f),
        use_uv_checker(false),
        checker_scale(8.0f),
        checker_color_a(1.0f,1.0f,1.0f),
        checker_color_b(0.1f,0.1f,0.1f),
        use_image_texture(false),
        image_pixels(nullptr),
        image_width(0),
        image_height(0),
        roughness_pixels(nullptr),
        roughness_width(0),
        roughness_height(0),
        metallic_pixels(nullptr),
        metallic_width(0),
        metallic_height(0){}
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
    m.metallic = 1.0f;
    m.roughness = m.fuzz;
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

inline material make_image_lambertian(
    const unsigned char* device_pixels,
    int width,
    int height
){
    material m;
    m.type = LAMBERTIAN;
    m.albedo = color(1.0f,1.0f,1.0f);

    if(device_pixels != nullptr && width > 0 && height > 0){
        m.use_image_texture = true;
        m.image_pixels = device_pixels;
        m.image_width = width;
        m.image_height = height;
    }

    return m;
}

inline material make_pbr_material(const color& base_color){
    material m;
    m.type = PBR;
    m.albedo = base_color;
    return m;
}

inline material make_emissive_lambertian(
    const color& albedo,
    const color& emitted_radiance
){
    material m = make_lambertian(albedo);
    m.emission = emitted_radiance;
    return m;
}

// Schlick 近似
__device__ inline float reflectance(float cosine, float ref_idx) {
    float r0 = (1.0f - ref_idx) / (1.0f + ref_idx);
    r0 = r0 * r0;
    return r0 + (1.0f - r0) * powf(1.0f - cosine, 5.0f);
}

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

    // 两个均匀随机数分别决定方位角和极角。
    const float u1 = random_float(state);
    const float u2 = random_float(state);

    const float phi = 2.0f * pi * u1;

    // 反解 GGX 分布的累积分布函数，得到微表面法线的极角。
    const float cos_theta = sqrtf(
        (1.0f - u2) /
        (1.0f + (alpha_squared - 1.0f) * u2)
    );
    const float sin_theta =
        sqrtf(fmaxf(0.0f, 1.0f - cos_theta * cos_theta));

    // 先在以表面法线为 Z 轴的局部坐标系里生成 H。
    const vec3 local_h(
        sin_theta * cosf(phi),
        sin_theta * sinf(phi),
        cos_theta
    );

    // 构造局部坐标系的切线和副切线，再把 H 转到世界坐标。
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

// GGX 半程向量 H 的概率密度：p(H) = D(H) * (N·H)。
__device__ inline float ggx_half_vector_pdf(
    float n_dot_h,
    float roughness
) {
    n_dot_h = fmaxf(n_dot_h, 0.0f);
    return ggx_distribution(n_dot_h, roughness) * n_dot_h;
}

// 将将半程向量 H 的概率密度转换为反射方向 L 的概率密度。
__device__ inline float ggx_reflection_pdf(
    float n_dot_h,
    float v_dot_h,
    float roughness
){
    const float abs_v_dot_h = fabsf(v_dot_h);
    if (abs_v_dot_h <= 1e-6f) {
        return 0.0f;
    }

    // 反射方向变换的雅可比：|dH / dL| = 1 / (4 * |V·H|)。
    return ggx_half_vector_pdf(n_dot_h, roughness) /
           (4.0f * abs_v_dot_h);
}

__device__ inline float pbr_mixture_pdf(
    const vec3& normal,
    const vec3& view_direction,
    const vec3& light_direction,
    float metallic,
    float roughness
) {
    const vec3 n = unit_vector(normal);
    const vec3 v = unit_vector(view_direction);
    const vec3 l = unit_vector(light_direction);

    const float n_dot_v = fmaxf(dot(n, v), 0.0f);
    const float n_dot_l = fmaxf(dot(n, l), 0.0f);
    if (n_dot_v <= 0.0f || n_dot_l <= 0.0f) {
        return 0.0f;
    }

    const vec3 half_sum = v + l;
    if (half_sum.near_zero()) {
        return 0.0f;
    }

    const vec3 h = unit_vector(half_sum);
    const float n_dot_h = fmaxf(dot(n, h), 0.0f);
    const float v_dot_h = fmaxf(dot(v, h), 0.0f);

    metallic = fminf(fmaxf(metallic, 0.0f), 1.0f);

    const float specular_probability =
        0.04f * (1.0f - metallic) + metallic;

    const float specular_pdf =
        ggx_reflection_pdf(n_dot_h, v_dot_h, roughness);
    const float diffuse_pdf = n_dot_l / pi;

    return specular_probability * specular_pdf +
           (1.0f - specular_probability) * diffuse_pdf;
}

// 将 sRGB 编码值转换为线性光照值。
__device__ inline float srgb_to_liner(float c){
    if(c <= 0.04045f){
        return c / 12.92f;
    }
    return powf((c + 0.055f) / 1.055f,2.4f);
}

// 双线性过滤,对指定的 RGBA 通道读取周围四个像素，再按横向、纵向距离加权
__device__ inline float sample_image_channel(
    const unsigned char* pixels,
    int width,
    int x0,int x1,
    int y0,int y1,
    float tx,float ty,
    int channel
){
    const int i00 = (y0 * width + x0) * 4 + channel;
    const int i10 = (y0 * width + x1) * 4 + channel;
    const int i11 = (y1 * width + x1) * 4 + channel;
    const int i01 = (y1 * width + x0) * 4 + channel;

    float c00 = pixels[i00] / 255.0f;
    float c10 = pixels[i10] / 255.0f;
    float c11 = pixels[i11] / 255.0f;
    float c01 = pixels[i01] / 255.0f;

    if(channel < 3){
        c00 = srgb_to_liner(c00);
        c10 = srgb_to_liner(c10);
        c11 = srgb_to_liner(c11);
        c01 = srgb_to_liner(c01);
    }

    const float top = c00 + tx * (c10 - c00);
    const float bottom = c01 + tx * (c11 - c01);

    return top + ty * (bottom - top);
}

__device__ inline float sample_data_texture(
    const unsigned char* pixels,
    int width,
    int height,
    float u,
    float v,
    float fallback
){
    if (pixels == nullptr || width <= 0 || height <= 0) {
        return fallback;
    }

    // 将 UV 限制在有效范围，并将 V 方向翻转以匹配图像行坐标。
    u = fminf(fmaxf(u, 0.0f), 1.0f);
    v = 1.0f - fminf(fmaxf(v, 0.0f), 1.0f);

    const float x = u * (width - 1);
    const float y = v * (height - 1);

    const int x0 = static_cast<int>(floorf(x));
    const int y0 = static_cast<int>(floorf(y));
    const int x1 = (x0 + 1 < width) ? x0 + 1 : x0;
    const int y1 = (y0 + 1 < height) ? y0 + 1 : y0;

    const float tx = x - x0;
    const float ty = y - y0;

    // 数据贴图使用 R 通道，直接归一化到 [0, 1]。
    const float c00 = pixels[(y0 * width + x0) * 4 + 0] / 255.0f;
    const float c10 = pixels[(y0 * width + x1) * 4 + 0] / 255.0f;
    const float c01 = pixels[(y1 * width + x0) * 4 + 0] / 255.0f;
    const float c11 = pixels[(y1 * width + x1) * 4 + 0] / 255.0f;

    const float top = c00 + tx * (c10 - c00);
    const float bottom = c01 + tx * (c11 - c01);
    return top + ty * (bottom - top);
}

// 读取命中点处的 PBR 参数，并对贴图值进行双线性采样。
__device__ inline void get_pbr_surface_parameters(
    const material& mat,
    const hit_record& rec,
    color& base_color,
    float& metallic,
    float& roughness
) {
    const float u = fminf(fmaxf(rec.uv.x, 0.0f), 1.0f);
    const float v = fminf(fmaxf(rec.uv.y, 0.0f), 1.0f);

    base_color = mat.albedo;
    if (mat.use_image_texture &&
        mat.image_pixels != nullptr &&
        mat.image_width > 0 &&
        mat.image_height > 0) {
        const float image_x = u * (mat.image_width - 1);
        const float image_y = (1.0f - v) * (mat.image_height - 1);

        const int x0 = static_cast<int>(floorf(image_x));
        const int y0 = static_cast<int>(floorf(image_y));
        const int x1 = (x0 + 1 < mat.image_width) ? x0 + 1 : x0;
        const int y1 = (y0 + 1 < mat.image_height) ? y0 + 1 : y0;

        const float tx = image_x - x0;
        const float ty = image_y - y0;

        base_color = color(
            sample_image_channel(
                mat.image_pixels, mat.image_width,
                x0, x1, y0, y1, tx, ty, 0
            ),
            sample_image_channel(
                mat.image_pixels, mat.image_width,
                x0, x1, y0, y1, tx, ty, 1
            ),
            sample_image_channel(
                mat.image_pixels, mat.image_width,
                x0, x1, y0, y1, tx, ty, 2
            )
        );
    }

    metallic = fminf(
        fmaxf(sample_data_texture(
            mat.metallic_pixels,
            mat.metallic_width,
            mat.metallic_height,
            u, v, mat.metallic
        ), 0.0f),
        1.0f
    );

    roughness = fminf(
        fmaxf(sample_data_texture(
            mat.roughness_pixels,
            mat.roughness_width,
            mat.roughness_height,
            u, v, mat.roughness
        ), 0.04f),
        1.0f
    );
}



// 统一入口
__device__ inline bool scatter(const material& mat,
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
            if (scatter_direction.near_zero()){
                scatter_direction = rec.normal;
            }
            // 漫反射不能穿到真实几何表面的下方
            if(dot(rec.geometric_normal, scatter_direction) <= 0.0f){
                return false;
            }
            scattered = ray(rec.p, scatter_direction);

            const vec3 outgoing = unit_vector(scattered.direction);
            const float n_dot_l = fmaxf(dot(unit_vector(rec.normal), outgoing), 0.0f);

            scattering_pdf = n_dot_l / pi;
            
            color surface_color = mat.albedo;
            if(mat.use_image_texture){
                // 将 UV 限制在 [0, 1]，防止换算出的像素索引越界。
                const float u = fminf(fmaxf(rec.uv.x,0.0f),1.0f);
                const float v = fminf(fmaxf(rec.uv.y,0.0f),1.0f);

                const float image_x = u * (mat.image_width - 1);
                const float image_y = (1.0f - v) * (mat.image_height - 1);

                const int x0 = static_cast<int>(floorf(image_x));
                const int y0 = static_cast<int>(floorf(image_y));
                const int x1 = (x0 + 1 < mat.image_width) ? x0 + 1 : x0;
                const int y1 = (y0 + 1 < mat.image_height) ? y0 + 1 : y0;

                const float tx = image_x - x0;
                const float ty = image_y - y0;

                const float red = sample_image_channel(
                    mat.image_pixels,mat.image_width,x0,x1,y0,y1,tx,ty,0
                );
                const float green = sample_image_channel(
                    mat.image_pixels,mat.image_width,x0,x1,y0,y1,tx,ty,1
                );
                const float blue = sample_image_channel(
                    mat.image_pixels,mat.image_width,x0,x1,y0,y1,tx,ty,2
                );
                const float alpha = sample_image_channel(
                    mat.image_pixels,mat.image_width,x0,x1,y0,y1,tx,ty,3
                );

                const color texture_color(red,green,blue);
                surface_color = alpha * texture_color + (1.0f - alpha) * mat.albedo;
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
            vec3 reflected = reflect(unit_vector(r_in.direction), rec.normal);
            scattered = ray(rec.p, reflected + mat.fuzz * random_unit_vector(state));
            attenuation = mat.albedo;
            return dot(scattered.direction, rec.normal) > 0.0f &&
                   dot(scattered.direction, rec.geometric_normal) > 0.0f;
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
        case PBR:{
            color base_color;
            float metallic;
            float roughness;

            get_pbr_surface_parameters(
                mat,
                rec,
                base_color,
                metallic,
                roughness
            );

            const vec3 normal = unit_vector(rec.normal);
            const vec3 view_direction = unit_vector(-r_in.direction);

            // 用金属度在镜面采样和漫反射采样之间分配概率。
            const float specular_probability =
                0.04f * (1.0f - metallic) + metallic;

            vec3 light_direction;

            if (random_float(state) < specular_probability) {
                // 先按 GGX 采样半程向量 H，再把入射方向反射成 L。
                const vec3 half_vector =
                    sample_ggx_half_vector(normal, roughness, state);

                light_direction = unit_vector(
                    reflect(-view_direction, half_vector)
                );
            } else {
                // normal + 随机球面方向产生余弦加权的半球采样。
                vec3 diffuse_direction =
                    normal + random_unit_vector(state);

                if (diffuse_direction.near_zero()) {
                    diffuse_direction = normal;
                }

                light_direction = unit_vector(diffuse_direction);
            }

            const float n_dot_l = fmaxf(dot(normal, light_direction), 0.0f);

            // 着色法线决定 BRDF，几何法线限制不透明反射的合法半球
            if (n_dot_l <= 0.0f || dot(rec.geometric_normal, light_direction) <= 0.0f) {
                return false;
            }

            const vec3 half_sum = view_direction + light_direction;
            if (half_sum.near_zero()) {
                return false;
            }

            const float total_pdf = pbr_mixture_pdf(
                normal,
                view_direction,
                light_direction,
                metallic,
                roughness
            );

            if (total_pdf <= 1e-8f) {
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

            // 蒙特卡洛路径权重：BRDF × cos(theta) / PDF。
            attenuation = brdf * (n_dot_l / total_pdf);
            scattered = ray(rec.p, light_direction);
            return true;
        }
    }
    return false;
}
#endif
