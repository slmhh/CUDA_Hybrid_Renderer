#ifndef OBJ_MATERIAL_LOADER_CUH
#define OBJ_MATERIAL_LOADER_CUH

#include "../../third_party/tiny_obj_loader.h"
#include "../materials/material.cuh"
#include "texture_loader.cuh"

#include <cstdio>
#include <string>
#include <vector>
#include <utility>

// 一组 OBJ/MTL 材质贴图；对象析构时释放持有的 GPU 纹理。
struct obj_material_texture_set {
    std::vector<device_texture> base_color;
    std::vector<device_texture> roughness;
    std::vector<device_texture> metallic;

    obj_material_texture_set(const obj_material_texture_set&) = delete;
    obj_material_texture_set& operator=(const obj_material_texture_set&) = delete;
    obj_material_texture_set(obj_material_texture_set&&) noexcept = default;
    obj_material_texture_set& operator=(obj_material_texture_set&&) noexcept = default;

    explicit obj_material_texture_set(size_t material_count)
        : base_color(material_count),
          roughness(material_count),
          metallic(material_count){}

    // 保留材质槽位，释放每个槽位中的像素，允许随后重试加载。
    void release() noexcept {
        for(auto* group : {&base_color, &roughness, &metallic}){
            for(auto& texture : *group){
                texture = device_texture{};
            }
        }
    }
};

// 加载 OBJ/MTL 引用的 Base Color、Roughness 和 Metallic 贴图
inline bool load_obj_material_textures(
    const std::vector<tinyobj::material_t>& obj_materials,
    const std::string& base_directory,
    obj_material_texture_set& output,
    std::string& error_message
){
    const size_t count = obj_materials.size();

    if(output.base_color.size() != count ||
        output.roughness.size() != count ||
        output.metallic.size() != count){
        error_message = "OBJ material texture set has an incorrect size.";
        return false;
    }

    // 整组贴图全部成功后再替换，失败时临时贴图随 next 自动释放。
    obj_material_texture_set next(count);
    // 加载一张可选贴图；空名称表示这个材质没有对应贴图。
    auto load_texture = [&](const std::string& texture_name,
                            device_texture& output_texture,
                            const char* texture_type) -> bool {
        if(texture_name.empty()){
            return true;
        }

        const std::string path = base_directory + texture_name;
        int source_channels = 0;
        texture_channel_stats red_stats;
        std::string texture_error;

        if(!load_and_upload_rgba_texture(
                path,
                output_texture,
                source_channels,
                &red_stats,
                texture_error
            )){
            error_message = std::string("Failed to load ") +
                texture_type + " texture " + path + ": " + texture_error;
            return false;
        }

        std::printf(
            "%s R channel: min=%u, max=%u, average=%.1f\n",
            texture_type,
            red_stats.min_value,
            red_stats.max_value,
            red_stats.average
        );

        std::printf(
            "Loaded %s texture: %s (%d x %d)\n",
            texture_type,
            path.c_str(),
            output_texture.view().width,
            output_texture.view().height
        );

        return true;
    };

    for (size_t i = 0; i < count; ++i){
        if(!load_texture(
                obj_materials[i].diffuse_texname,
                next.base_color[i],
                "Base Color"
            )){
            return false;
        }
    }

    for (size_t i = 0; i < count; ++i){
        const tinyobj::material_t& material = obj_materials[i];

        // 兼容 roughness 贴图的新字段和旧式高光贴图字段
        const std::string& roughness_name =
            !material.roughness_texname.empty()
                ? material.roughness_texname
                : material.specular_highlight_texname;

        // 兼容 metallic、reflection，以及此模型使用的 map_refl
        std::string metallic_name =
            !material.metallic_texname.empty()
                ? material.metallic_texname
                : material.reflection_texname;

        if(metallic_name.empty()){
            const auto legacy_metallic =
                material.unknown_parameter.find("map_refl");

            if(legacy_metallic != material.unknown_parameter.end()){
                metallic_name = legacy_metallic->second;
            }
        }

        if(!load_texture(
                roughness_name,
                next.roughness[i],
                "Roughness"
            ) ||
            !load_texture(
                metallic_name,
                next.metallic[i],
                "Metallic"
            )){
            return false;
        }
    }

    output = std::move(next);
    error_message.clear();
    return true;
}

// 将 OBJ/MTL 材质和对应的 GPU 贴图转换为渲染器的 material。
inline bool convert_obj_materials(
    const std::vector<tinyobj::material_t>& obj_materials,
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

    for (size_t i = 0; i < count; ++i){
        const tinyobj::material_t& source = obj_materials[i];

        const color diffuse_color(
            source.diffuse[0],
            source.diffuse[1],
            source.diffuse[2]
        );

        material converted = make_pbr_material(diffuse_color);

        const auto base = textures.base_color[i].view();
        if(base.pixels != nullptr){
            converted.use_image_texture = true;
            converted.image_pixels = base.pixels;
            converted.image_width = base.width;
            converted.image_height = base.height;
        }

        converted.metallic = fminf(
            fmaxf(static_cast<float>(source.metallic), 0.0f),
            1.0f
        );

        // 当前模型若没有提供有效的 MTL 粗糙度标量，使用 0.6 作为回退值；
        // 粗糙度贴图存在时，着色阶段会根据 UV 采样贴图。
        const float source_roughness =
            source.roughness > 0.0f
                ? static_cast<float>(source.roughness)
                : 0.6f;

        converted.roughness = fminf(
            fmaxf(source_roughness, 0.0f),
            1.0f
        );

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

#endif