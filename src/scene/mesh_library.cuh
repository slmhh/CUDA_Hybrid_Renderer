#pragma once

#include "scene_object.hpp"
#include "../loading/mesh_converter.cuh"
#include <climits>
#include <limits>
#include <utility>
#include <map>
#include <tuple>
#include <cmath>

// 启动时注册资源，渲染期间只读。ID 从 1 开始，实例只保存 ID。
class mesh_library {
    // 同一文件可以按不同的坐标修正、目标高度或 MTL 规则导入。
    using import_key = std::tuple<std::string, float, float, float, float, mtl_mapping>;
    std::map<import_key, mesh_id> imports_;
    texture_library textures_;
    std::vector<obj_mesh_data> meshes_;
    std::vector<obj_material> materials_;

public:
    const texture_library& textures() const noexcept { return textures_; }

    mesh_id load(const std::string& path, const obj_transform& options,
                 std::string& warning, std::string& error,
                 mtl_mapping mapping = mtl_mapping::standard){
        warning.clear();
        const auto file = normalized_asset_path(path,error);
        if(file.empty()) return invalid_mesh_id;
        if(!std::isfinite(options.pitch) || !std::isfinite(options.yaw) ||
           !std::isfinite(options.target_height) || options.target_height < 0 ||
           !std::isfinite(options.floor_y)){
            error = "Invalid OBJ transform: " + file;
            return invalid_mesh_id;
        }
        // 不缩放时 convert_obj_mesh 不使用 floor_y。
        const import_key key{file,options.pitch,options.yaw,options.target_height,
                             options.target_height == 0 ? 0.0f : options.floor_y,mapping};
        const auto hit = imports_.find(key);
        if(hit != imports_.end()) return hit->second;

        obj_mesh_source source;
        obj_mesh_data data;
        if(!load_obj_source(file,source,warning,error,mapping,&textures_) ||
           !convert_obj_mesh(source,options,data,error)) return invalid_mesh_id;
        const auto entry = imports_.emplace(key,invalid_mesh_id).first;
        try {
            const auto id = add(std::move(data),std::move(source.materials));
            if(id){
                entry->second = id;
                return id;
            }
            error = "Cannot register OBJ mesh: " + file;
        } catch(...) {
            imports_.erase(entry);
            throw;
        }
        imports_.erase(entry);
        return invalid_mesh_id;
    }

    // 直接注册程序生成的网格，没有文件身份，保留每次分配新 ID 的语义。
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

