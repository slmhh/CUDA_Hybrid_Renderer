#pragma once

#include "texture_library.hpp"
#include "../../third_party/tiny_obj_loader.h"
#include <array>
#include <memory>
#include <string>
#include <vector>

// 已知导出器可显式启用备用映射
enum class mtl_mapping {
    standard,
    legacy_ns_reflection
};

// 两个后端共享同一份只读像素
struct obj_material {
    std::string name;
    std::array<float, 3> base_color{0.8f, 0.8f, 0.8f};
    float roughness = 0.6f;
    float metallic = 0.0f;
    std::shared_ptr<const image_data> base_image;
    std::shared_ptr<const image_data> roughness_image;
    std::shared_ptr<const image_data> metallic_image;
};

// 保留原坐标、独立角点索引和 MTL 顺序
struct obj_mesh_source {
    tinyobj::attrib_t attrib;
    std::vector<tinyobj::shape_t> shapes;
    std::vector<obj_material> materials;
};

bool load_obj_source(const std::string& path,
    obj_mesh_source& output,
    std::string& warning,
    std::string& error,
    mtl_mapping mapping = mtl_mapping::standard,
    texture_library* shared_textures = nullptr);
