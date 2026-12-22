#pragma once

#include "../rendering/path_tracer/color.cuh"

enum MaterialType{
    LAMBERTIAN = 0,
    METAL      = 1,
    DIELECTRIC = 2,
    PBR        = 3
};

// 材质只借用 RGBA8 贴图指针，像素存储须在整个渲染期间有效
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
    const unsigned char* image_pixels;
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
