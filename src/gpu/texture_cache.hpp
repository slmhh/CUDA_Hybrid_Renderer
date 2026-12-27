#pragma once

#include "../loading/texture_library.hpp"
#include <utility>

// 每个后端、每种 GPU 存储格式分别建表。键持有只读像素，防止地址回收后误命中。
// 构建新材质表时可复用旧表中的分配，整组成功后再移动替换。
template<class Texture>
class texture_cache {
    std::unordered_map<image_ref, std::shared_ptr<const Texture>> owners_;

public:
    texture_cache() = default;
    texture_cache(const texture_cache&) = delete;
    texture_cache& operator=(const texture_cache&) = delete;
    texture_cache(texture_cache&&) noexcept = default;
    texture_cache& operator=(texture_cache&&) noexcept = default;

    template<class Upload>
    const Texture* acquire(const image_ref& image, const texture_cache& previous, Upload upload){
        if(!image || !image->valid()) return nullptr;
        const auto current = owners_.find(image);
        if(current != owners_.end()) return current->second.get();

        const auto old = previous.owners_.find(image);
        if(old != previous.owners_.end()){
            owners_.emplace(image, old->second);
            return old->second.get();
        }
        auto texture = std::make_shared<Texture>();
        if(!upload(*texture)) return nullptr;
        return owners_.emplace(image,std::move(texture)).first->second.get();
    }

    std::size_t size() const noexcept { return owners_.size(); }
    void clear() noexcept { owners_.clear(); }
};
