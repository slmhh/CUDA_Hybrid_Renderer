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
    bool use_image_texture;
    const unsigned char* image_pixels; // RGB像素数据
    int image_width;
    int image_height;

    __host__ __device__ material()
        : type(LAMBERTIAN), 
        albedo(1.0f, 1.0f, 1.0f),
        fuzz(0.0f),
        ir(1.0f),
        use_uv_checker(false),
        checker_scale(8.0f),
        checker_color_a(1.0f,1.0f,1.0f),
        checker_color_b(0.1f,0.1f,0.1f),
        use_image_texture(false),
        image_pixels(nullptr),
        image_width(0),
        image_height(0) {}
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

// Schlick 近似
__device__ inline float reflectance(float cosine, float ref_idx) {
    float r0 = (1.0f - ref_idx) / (1.0f + ref_idx);
    r0 = r0 * r0;
    return r0 + (1.0f - r0) * powf(1.0f - cosine, 5.0f);
}

// 将 sRGB 编码值转换为线性光照值。
__device__ inline float srgb_to_liner(float c){
    if(c <= 0.04045f){
        return c / 12.92f;
    }
    return powf((c + 0.055f) / 1.055f,2.4f);
}

// 把线性光照值编码为显示器使用的 sRGB 值。
__device__ inline float linear_to_srgb(float c){
    c = fmaxf(c,0.0f);

    if(c <= 0.0031308f){
        return 12.92f * c;
    }

    return 1.055 * powf(c,1.0f / 2.4f) - 0.055f;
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