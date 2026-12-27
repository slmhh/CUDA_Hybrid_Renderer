#pragma once

#include "obj_loader.hpp"
#include "../gpu/texture_cache.hpp"
#include "../gpu/cuda/device_texture.cuh"
#include "../materials/material.cuh"

#include <string>
#include <vector>
#include <utility>

// 所有槽位只借用同一缓存的 RGBA8，颜色解码由 CUDA 采样函数负责。
struct obj_material_texture_set {
    struct slot {
        gpu_texture_image image{};
        gpu_texture_image view() const noexcept { return image; }
    };
    texture_cache<device_texture> cache;
    std::vector<slot> base_color, roughness, metallic;

    obj_material_texture_set(const obj_material_texture_set&) = delete;
    obj_material_texture_set& operator=(const obj_material_texture_set&) = delete;
    obj_material_texture_set(obj_material_texture_set&&) noexcept = default;
    obj_material_texture_set& operator=(obj_material_texture_set&&) noexcept = default;

    explicit obj_material_texture_set(size_t material_count)
        : base_color(material_count),
          roughness(material_count),
          metallic(material_count){}

    // 保留材质槽位，释放每个槽位中的像素，允许随后重试加载
    void release() noexcept {
        for(auto* group : {&base_color, &roughness, &metallic}){
            for(auto& texture : *group){
                texture = {};
            }
        }
        cache.clear();
    }
};

// 仅上传已解码像素，不再读取文件。整组成功后才替换旧纹理
inline bool upload_obj_material_textures(
    const std::vector<obj_material>& materials,
    obj_material_texture_set& output,
    std::string& error
){
    obj_material_texture_set next(materials.size());
    auto upload = [&](const image_ref& image, obj_material_texture_set::slot& dst){
        if(!image){
            return true;
        }
        if(!image->valid()){
            error = "Invalid RGBA8 material image.";
            return false;
        }
        const auto* owner = next.cache.acquire(image,output.cache,[&](device_texture& tex){
            return tex.upload(image->pixels.data(),image->width,image->height,error);
        });
        if(!owner) return false;
        dst.image = owner->view();
        return true;
    };
    for(std::size_t i = 0; i < materials.size();i++){
        const auto& src = materials[i];
        if(!upload(src.base_image, next.base_color[i]) ||
            !upload(src.roughness_image, next.roughness[i]) ||
            !upload(src.metallic_image, next.metallic[i])){
                return false;
        }
    }
    output = std::move(next);
    error.clear();
    return true;
}

// 将 OBJ/MTL 材质和对应的 GPU 贴图转换为渲染器的 material
inline bool convert_obj_materials(
    const std::vector<obj_material>& obj_materials,
    const obj_material_texture_set& textures,
    std::vector<material>& output,
    std::string& error_message
){
    const size_t count = obj_materials.size();

    // 每种贴图的指针、宽度和高度都必须与 OBJ 材质数量对应
    if(textures.base_color.size() != count ||
        textures.roughness.size() != count ||
        textures.metallic.size() != count){
        error_message = "OBJ material texture arrays have inconsistent sizes.";
        return false;
    }

    output.clear();
    output.reserve(count);

    for(size_t i = 0;i < count;i++){
        const obj_material& source = obj_materials[i];

        const color diffuse_color(
            source.base_color[0],
            source.base_color[1],
            source.base_color[2]
        );

        material converted = make_pbr_material(diffuse_color);

        const auto base = textures.base_color[i].view();
        if(base.pixels != nullptr){
            converted.use_image_texture = true;
            converted.image_pixels = base.pixels;
            converted.image_width = base.width;
            converted.image_height = base.height;
        }

        // CPU 导入时已区分缺省值和显式 0，着色时再限制最小粗糙度
        converted.metallic = source.metallic;
        converted.roughness = source.roughness;

        const auto roughness = textures.roughness[i].view();
        converted.roughness_pixels = roughness.pixels;
        converted.roughness_width = roughness.width;
        converted.roughness_height = roughness.height;

        const auto metallic = textures.metallic[i].view();
        converted.metallic_pixels = metallic.pixels;
        converted.metallic_width = metallic.width;
        converted.metallic_height = metallic.height;

        output.push_back(converted);
    }

    error_message.clear();
    return true;
}
