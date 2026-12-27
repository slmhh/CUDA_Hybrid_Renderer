#pragma once

#include "image_data.hpp"
#include <cstdint>
#include <memory>
#include <unordered_map>

using texture_id = std::uint32_t;
inline constexpr texture_id invalid_texture_id = 0;
using image_ref = std::shared_ptr<const image_data>;

// OBJ 和图片共用相同的路径规则，失败时返回空字符串并填写错误。
std::string normalized_asset_path(const std::string& path, std::string& error);

// ID 从 1 开始，在本资源库生命周期内有效。通过只读共享指针借用像素。
class texture_library {
    std::unordered_map<std::string, texture_id> paths_;
    std::vector<image_ref> images_;

public:
    texture_id load(const std::string& path, std::string& error);
    image_ref find(texture_id id) const noexcept {
        return id && id <= images_.size() ? images_[id - 1] : nullptr;
    }
    std::size_t size() const noexcept { return images_.size(); }
};
