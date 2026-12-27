#include "texture_library.hpp"
#include <filesystem>
#include <limits>
#include <utility>

std::string normalized_asset_path(const std::string& path, std::string& error) {
    namespace fs = std::filesystem;
    error.clear();
    if(path.empty()){
        error = "Empty asset path.";
        return {};
    }
    std::error_code ec;
    const auto absolute = fs::absolute(path, ec);
    if(!ec){
        const auto result = fs::weakly_canonical(absolute, ec);
        if(!ec) return result.string();
    }
    error = "Invalid asset path: " + path + " (" + ec.message() + ")";
    return {};
}

texture_id texture_library::load(const std::string& path, std::string& error) {
    const auto key = normalized_asset_path(path, error);
    if(key.empty()) return invalid_texture_id;
    const auto found = paths_.find(key);
    if(found != paths_.end()) return found->second;
    if(images_.size() >= std::numeric_limits<texture_id>::max()){
        error = "Texture ID limit reached.";
        return invalid_texture_id;
    }
    auto image = std::make_shared<image_data>();
    // 完成解码后才发布 ID，失败的路径下次仍可重试。
    if(!load_rgba_image(key, *image, error)) return invalid_texture_id;
    images_.push_back(std::move(image));
    const auto id = static_cast<texture_id>(images_.size());
    try {
        paths_.emplace(key, id);
    } catch(...) {
        images_.pop_back();
        throw;
    }
    return id;
}
