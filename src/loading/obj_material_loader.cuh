#ifndef OBJ_MATERIAL_LOADER_CUH
#define OBJ_MATERIAL_LOADER_CUH

#include "../../third_party/tiny_obj_loader.h"
#include "../materials/material.cuh"
#include "texture_loader.cuh"

#include <cstdio>
#include <string>
#include <vector>
#include <cuda_runtime.h>

// 一张已上传到 GPU 的纹理及其尺寸。
struct gpu_texture_image {
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
};

// 一组 OBJ/MTL 材质贴图；对象析构时释放持有的 GPU 纹理。
struct obj_material_texture_set {
    std::vector<gpu_texture_image> base_color;
    std::vector<gpu_texture_image> roughness;
    std::vector<gpu_texture_image> metallic;

    explicit obj_material_texture_set(std::size_t material_count)
        : base_color(material_count),
          roughness(material_count),
          metallic(material_count) {}

    ~obj_material_texture_set() {
        release();
    }

    obj_material_texture_set(const obj_material_texture_set&) = delete;
    obj_material_texture_set& operator=(const obj_material_texture_set&) = delete;

    void release() {
        release_group(base_color);
        release_group(roughness);
        release_group(metallic);
    }

private:
    static void release_group(std::vector<gpu_texture_image>& textures) {
        for (gpu_texture_image& texture : textures) {
            if (texture.pixels != nullptr) {
                cudaFree(texture.pixels);
                texture.pixels = nullptr;
            }

            texture.width = 0;
            texture.height = 0;
        }
    }
};

// 加载 OBJ/MTL 引用的 Base Color、Roughness 和 Metallic 贴图
inline bool load_obj_material_textures(
    const std::vector<tinyobj::material_t>& obj_materials,
    const std::string& base_directory,
    obj_material_texture_set& output,
    std::string& error_message
) {
    const std::size_t count = obj_materials.size();

    if (output.base_color.size() != count ||
        output.roughness.size() != count ||
        output.metallic.size() != count) {
        error_message = "OBJ material texture set has an incorrect size.";
        return false;
    }

    // 加载一张可选贴图；空名称表示这个材质没有对应贴图。
    auto load_texture = [&](const std::string& texture_name,
                            gpu_texture_image& output_texture,
                            const char* texture_type) -> bool {
        if (texture_name.empty()) {
            return true;
        }

        const std::string path = base_directory + texture_name;
        int source_channels = 0;
        texture_channel_stats red_stats;
        std::string texture_error;

        if (!load_and_upload_rgba_texture(
                path,
                output_texture.pixels,
                output_texture.width,
                output_texture.height,
                source_channels,
                red_stats,
                texture_error
            )) {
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
            output_texture.width,
            output_texture.height
        );

        return true;
    };

    for (std::size_t i = 0; i < count; ++i) {
        if (!load_texture(
                obj_materials[i].diffuse_texname,
                output.base_color[i],
                "Base Color"
            )) {
            output.release();
            return false;
        }
    }

    for (std::size_t i = 0; i < count; ++i) {
        const tinyobj::material_t& material = obj_materials[i];

        // 兼容 roughness 贴图的新字段和旧式高光贴图字段。
        const std::string& roughness_name =
            !material.roughness_texname.empty()
                ? material.roughness_texname
                : material.specular_highlight_texname;

        // 兼容 metallic、reflection，以及此模型使用的 map_refl。
        std::string metallic_name =
            !material.metallic_texname.empty()
                ? material.metallic_texname
                : material.reflection_texname;

        if (metallic_name.empty()) {
            const auto legacy_metallic =
                material.unknown_parameter.find("map_refl");

            if (legacy_metallic != material.unknown_parameter.end()) {
                metallic_name = legacy_metallic->second;
            }
        }

        if (!load_texture(
                roughness_name,
                output.roughness[i],
                "Roughness"
            ) ||
            !load_texture(
                metallic_name,
                output.metallic[i],
                "Metallic"
            )) {
            output.release();
            return false;
        }
    }

    error_message.clear();
    return true;
}

// 将 OBJ/MTL 材质和对应的 GPU 贴图转换为渲染器的 material。
inline bool convert_obj_materials(
    const std::vector<tinyobj::material_t>& obj_materials,
    const obj_material_texture_set& textures,
    std::vector<material>& output,
    std::string& error_message
) {
    const std::size_t count = obj_materials.size();

    // 每种贴图的指针、宽度和高度都必须与 OBJ 材质数量对应。
    if(textures.base_color.size() != count ||
        textures.roughness.size() != count ||
        textures.metallic.size() != count){
        error_message = "OBJ material texture arrays have inconsistent sizes.";
        return false;
    }

    output.clear();
    output.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
        const tinyobj::material_t& source = obj_materials[i];

        const color diffuse_color(
            source.diffuse[0],
            source.diffuse[1],
            source.diffuse[2]
        );

        material converted = make_pbr_material(diffuse_color);

        const gpu_texture_image& base = textures.base_color[i];
        if (base.pixels != nullptr) {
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

        const gpu_texture_image& roughness = textures.roughness[i];
        converted.roughness_pixels = roughness.pixels;
        converted.roughness_width = roughness.width;
        converted.roughness_height = roughness.height;

        const gpu_texture_image& metallic = textures.metallic[i];
        converted.metallic_pixels = metallic.pixels;
        converted.metallic_width = metallic.width;
        converted.metallic_height = metallic.height;

        output.push_back(converted);
    }

    error_message.clear();
    return true;
}

#endif