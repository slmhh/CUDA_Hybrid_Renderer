#pragma once

#include "../scene/scene.hpp"

// 选择属于编辑器状态。只保存 ID，避免对象数组扩容或删除后留下悬空指针。
class selection {
    object_id selected_id_ = invalid_object_id;

public:
    object_id selected_id() const noexcept { return selected_id_; }
    void clear() noexcept { selected_id_ = invalid_object_id; }

    bool select(const scene& world, object_id id) {
        if (!world.find(id)) return false;
        selected_id_ = id;
        return true;
    }

    const scene_object* selected_object(const scene& world) const {
        return world.find(selected_id_);
    }

    bool valid(const scene& world) const { return selected_object(world) != nullptr; }

    // 保留隐藏对象，用户仍可切回它并恢复显示。
    bool select_next(const scene& world) {
        const auto& objects = world.objects();
        if (objects.empty()) {
            clear();
            return false;
        }
        for (size_t i = 0; i < objects.size(); ++i) {
            if (objects[i].id() == selected_id_) {
                selected_id_ = objects[(i + 1) % objects.size()].id();
                return true;
            }
        }
        // 首次选择或原对象已经删除。
        selected_id_ = objects.front().id();
        return true;
    }
};
