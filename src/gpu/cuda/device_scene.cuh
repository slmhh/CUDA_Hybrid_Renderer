#pragma once

#include "device_buffer.cuh"
#include "../../geometry/hittable_list.cuh"
#include "../../scene/scene_builder.cuh"

// 独占四组场景数组，材质中的像素指针仍由外部 device_texture 持有
class device_scene{
    device_buffer<shape> shapes_;
    device_buffer<vertex> vertices_;
    device_buffer<bvh_node> nodes_;
    device_buffer<material> materials_;

public:
    // 按需生成只读视图。场景释放或被替换后，旧视图失效
    hittable_list view() const {
        hittable_list world;
        world.objects = shapes_.data();
        world.vertices = vertices_.data();
        world.bvh_nodes = nodes_.data();
        world.materials = materials_.data();
        world.count = static_cast<int>(shapes_.size());
        world.bvh_count = static_cast<int>(nodes_.size());
        world.material_count = static_cast<int>(materials_.size());
        return world;
    }

    void release() noexcept {
        *this = device_scene{};
    }

    // 仅替换同样数量的材质，确保图元保存的下标继续有效。
    bool update_materials(const std::vector<material>& values, std::string& error){
        if(values.size() != materials_.size()){
            error = "Material slot count changed.";
            return false;
        }
        return values.empty() || materials_.upload(values.data(),values.size(),error);
    }

    bool upload(const scene_builder& scene, std::string& error){
        if(!scene.ready()){
            error = "Scene is empty or BVH needs rebuilding.";
            return false;
        }
        device_scene next;
        auto copy = [&](auto& buffer, const auto& values, const char* name) {
            if(buffer.upload(values.data(), values.size(), error)){
                return true;
            }
            error = std::string(name) + ": " + error;
            return false;
        };
        if(!copy(next.shapes_, scene.shapes(), "shapes") ||
            !copy(next.vertices_, scene.vertices(), "vertices") ||
            !copy(next.nodes_, scene.bvh_nodes(), "bvh_nodes") ||
            !copy(next.materials_, scene.materials(), "materials")){
                return false;
        }

        *this = std::move(next);
        return true;
    }
};
