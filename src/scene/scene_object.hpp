#pragma once

#include <cstdint>
#include <string>
#include <optional>

#include "solid_object.hpp"
#include "transform.hpp"

// 场景对象的唯一标识符
using object_id = std::uint64_t;

// 0 表示无效对象，例如编辑器没有选中任何对象
inline constexpr object_id invalid_object_id = 0;

// 场景中的独立对象
struct scene_object{
    friend class scene;
    std::string name;                   // 用于编辑器显示和调试的对象名称
    bool visible = true;                 // 是否参与渲染
    solid_properties solid{};
    
    object_id id() const noexcept {
        return id_;
    }
    object_id parent_id() const noexcept {
        return parent_id_;
    }
    bool is_root() const noexcept {
        return parent_id_ == invalid_object_id;
    }
    const transform& local_transform() const noexcept {
        return local_transform_;
    }
    const math3d::mat4& world_matrix() const noexcept {
        return world_matrix_;
    }
    const std::optional<math3d::mat3>& normal_matrix() const noexcept {
        return normal_matrix_;
    }
    bool has_valid_normal_matrix() const noexcept {
        return normal_matrix_.has_value();
    }
    math3d::vec3 world_position() const noexcept {
        return math3d::vec3(
            world_matrix_.at(0,3),
            world_matrix_.at(1,3),
            world_matrix_.at(2,3)
        );
    }
    private:
        object_id id_ = invalid_object_id;
        object_id parent_id_ = invalid_object_id;
        math3d::mat4 world_matrix_ = math3d::mat4::identity();
        std::optional<math3d::mat3> normal_matrix_;
        
        transform local_transform_{};
        math3d::mat4 local_matrix_ = math3d::mat4::identity();
        bool local_dirty_ = true;
    };