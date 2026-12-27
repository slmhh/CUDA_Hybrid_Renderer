#pragma once

#include "scene_object.hpp"
#include "../loading/mesh_converter.cuh"
#include <climits>
#include <limits>
#include <utility>

// 启动时注册资源，渲染期间只读。ID 从 1 开始，实例只保存 ID。
class mesh_library {
    std::vector<obj_mesh_data> meshes_;
    std::vector<obj_material> materials_;

public:
    mesh_id add(obj_mesh_data data, std::vector<obj_material> materials){
        const auto& geometry = data.geometry;
        if(!geometry.valid() || geometry.indices.empty() ||
           geometry.triangle_count() != data.triangle_material_ids.size() ||
           meshes_.size() >= std::numeric_limits<mesh_id>::max() ||
           materials.size() > INT_MAX - materials_.size()){
            return invalid_mesh_id;
        }

        // 各 OBJ 的材质编号都从 0 开始，统一加上前缀偏移，-1 留给默认材质。
        const int base = static_cast<int>(materials_.size());
        for(int& id : data.triangle_material_ids){
            id = id >= 0 && static_cast<size_t>(id) < materials.size() ? base + id : -1;
        }
        meshes_.push_back(std::move(data));
        try {
            materials_.insert(materials_.end(), materials.begin(), materials.end());
        } catch(...) {
            meshes_.pop_back();
            throw;
        }
        return static_cast<mesh_id>(meshes_.size());
    }

    const obj_mesh_data* find(mesh_id id) const noexcept {
        return id && id <= meshes_.size() ? &meshes_[id - 1] : nullptr;
    }
    const auto& materials() const noexcept { return materials_; }
    size_t size() const noexcept { return meshes_.size(); }
};
