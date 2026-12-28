#pragma once

#include "scene_object.hpp"
#include <optional>
#include <unordered_map>

// 空通道继承原材质（包括贴图）。有值时使用线性空间常量，0 也是有效覆盖。
struct material_override {
    std::optional<math3d::vec3> base_color;
    std::optional<float> roughness;
    std::optional<float> metallic;

    bool empty() const { return !base_color && !roughness && !metallic; }
    bool valid() const {
        auto unit = [](float v) { return v >= 0 && v <= 1; };
        return (!roughness || unit(*roughness)) && (!metallic || unit(*metallic)) &&
               (!base_color || (unit(base_color->x) && unit(base_color->y) && unit(base_color->z)));
    }
    bool operator==(const material_override& b) const {
        return roughness == b.roughness && metallic == b.metallic &&
            base_color.has_value() == b.base_color.has_value() &&
            (!base_color || (base_color->x == b.base_color->x &&
                             base_color->y == b.base_color->y &&
                             base_color->z == b.base_color->z));
    }
};

// 每个对象最多一份覆盖，用稳定的对象 ID 作键。原始 OBJ 材质仍按面共享。
class material_library {
    friend class scene;
    std::unordered_map<object_id, material_override> overrides_;
public:
    material_override get(object_id id) const {
        const auto it = overrides_.find(id);
        return it == overrides_.end() ? material_override{} : it->second;
    }
    std::size_t size() const { return overrides_.size(); }
};
