#pragma once

#include "selection.hpp"
#include "../core/input.hpp"
#include <algorithm>
#include <cmath>
#include <unordered_map>

// 键盘编辑通过 Scene 修改对象属性。初始快照仅用于复位和缩放限幅。
class object_controls {
    struct snapshot {
        transform local;
        bool visible;
        light_properties light;
        material_override material;
    };
    std::unordered_map<object_id, snapshot> initial_;
    object_id initial_selection_;
    selection current_;

    static float extent(const math3d::vec3& s) {
        return std::max({std::abs(s.x), std::abs(s.y), std::abs(s.z)});
    }

public:
    object_controls(const scene& world, object_id initial) : initial_selection_(initial) {
        for (const auto& obj : world.objects()) {
            initial_.emplace(obj.id(), snapshot{obj.local_transform(), obj.visible, obj.light(), world.materials().get(obj.id())});
        }
        current_.select(world, initial);
    }

    selection& selected() { return current_; }
    const selection& selected() const { return current_; }

    // 复位启动时存在的对象，跳过后来删除的对象。
    void reset(scene& world) {
        for (const auto& [id, saved] : initial_) {
            const auto* obj = world.find(id);
            if (!obj) continue;
            if (obj->is_light()) world.set_light(id, saved.light);
            else world.set_material_override(id, saved.material);
            world.set_local_transform(id, saved.local);
            world.set_visible(id, saved.visible);
        }
        current_.clear();
        if (!current_.select(world, initial_selection_)) current_.select_next(world);
    }

    void update(scene& world, const input_frame& frame, float dt) {
        using K = key_code;
        if (frame.was_key_pressed(K::R)) {
            reset(world);
            return;
        }
        if (frame.was_key_pressed(K::TAB)) current_.select_next(world);
        const auto* obj = current_.selected_object(world);
        if (!obj) {
            current_.clear();
            return;
        }
        const auto id = obj->id();
        if (frame.was_key_pressed(K::H)) world.set_visible(id, !obj->visible);

        // 方向相反的输入互相抵消，每帧最多提交一次 Transform。
        auto axis = [&](K positive, K negative) {
            return frame.is_key_down(positive) - frame.is_key_down(negative);
        };
        // 方括号每按一次改变半档。H 独立控制可见性，保持原亮度。
        if (obj->is_light()) {
            const int steps = frame.was_key_pressed(K::RIGHT_BRACKET) -
                              frame.was_key_pressed(K::LEFT_BRACKET);
            if (steps) {
                auto light = obj->light();
                light.intensity = std::clamp(light.intensity * std::exp2(0.5f * steps), 0.01f, 1024.0f);
                world.set_light(id, light);
            }
        }
        else {
            const int rough = frame.was_key_pressed(K::K) - frame.was_key_pressed(K::J);
            const int metal = frame.was_key_pressed(K::L) - frame.was_key_pressed(K::N);
            if (frame.was_key_pressed(K::U)) {
                world.set_material_override(id, {});
            } else if (rough || metal || frame.was_key_pressed(K::C)) {
                auto edit = world.materials().get(id);
                // 贴图没有唯一标量。首次调节以 0.5 为起点，实体使用自身参数。
                auto step = [](float value, int delta) {
                    return std::clamp(value + 0.1f * delta, 0.0f, 1.0f);
                };
                if (rough) edit.roughness = step(edit.roughness.value_or(
                    obj->is_mesh() ? 0.5f : obj->solid.roughness), rough);
                if (metal) edit.metallic = step(edit.metallic.value_or(
                    obj->is_mesh() ? 0.5f : obj->solid.metallic), metal);
                if (frame.was_key_pressed(K::C)) {
                    if (edit.base_color) edit.base_color.reset();
                    else edit.base_color = math3d::vec3(0.12f,0.45f,0.95f);
                }
                world.set_material_override(id, edit);
            }
        }
        const int x = axis(K::D, K::A), z = axis(K::S, K::W);
        const int yaw = axis(K::Q, K::E), zoom = axis(K::RIGHT, K::LEFT);
        if (dt <= 0 || !(x || z || yaw || zoom)) return;

        transform t = obj->local_transform();
        t.position.x += x * 2.0f * dt;
        t.position.z += z * 2.0f * dt;
        // 均匀球灯旋转不改变照明，用 Q/E 调节高度。
        if (obj->is_light()) t.position.y += yaw * 2.0f * dt;
        else t.rotation.y += yaw * math3d::radians(90.0f) * dt;
        if (zoom) {
            // 每秒放大两倍或减半，各轴共用一个倍率，保留地面等对象的宽高比。
            const float size = extent(t.scale);
            const auto it = initial_.find(id);
            const float base = it == initial_.end() ? 1.0f : extent(it->second.local.scale);
            if (size > 0 && base > 0) {
                const float next = std::clamp(size * std::exp2(zoom * dt), base * 0.1f, base * 5.0f);
                t.scale = t.scale * (next / size);
            }
        }
        world.set_local_transform(id, t);
    }
};
