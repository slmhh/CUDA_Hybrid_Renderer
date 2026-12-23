#pragma once

#include <cstdint>
#include <string>

#include "solid_object.hpp"

using object_id = std::uint64_t;
#pragma once

#include <cstdint>
#include <string>

#include "solid_object.hpp"

// 场景对象的唯一标识符
using object_id = std::uint64_t;

// 0 表示无效对象，例如编辑器没有选中任何对象
inline constexpr object_id invalid_object_id = 0;

// 场景中的独立对象
struct scene_object{
    object_id id = invalid_object_id;   // 当前场景中的唯一 ID
    std::string name;                   // 用于编辑器显示和调试的对象名称
    bool visible = true;                 // 是否参与渲染
    solid_object solid{};
};