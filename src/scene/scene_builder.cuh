#ifndef SCENE_BUILDER_CUH
#define SCENE_BUILDER_CUH

#include "../geometry/shape.cuh"
#include "../geometry/mesh.cuh"
#include "../materials/material.cuh"
#include "../acceleration/bvh_builder.cuh"
#include <climits>
#include <cmath>
#include <vector>

// CPU 追踪场景拥有顶点和图元
class scene_builder {
    std::vector<vertex> vertices_;
    std::vector<shape> shapes_;
    std::vector<material> materials_;
    std::vector<bvh_node> nodes_;

    static constexpr size_t max_shapes = static_cast<size_t>(INT_MAX) / 2 + 1;
    bool valid_material(int id) const {
        return id >= 0 && static_cast<size_t>(id) < materials_.size();
    }
    bool valid_vertex(int id) const {
        return id >= 0 && static_cast<size_t>(id) < vertices_.size();
    }
    static bool finite_point(const point3& p) {
        return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
    }

public:
    const auto& vertices() const {
        return vertices_;
    }
    const auto& shapes() const {
        return shapes_;
    }
    const auto& materials() const {
        return materials_;
    }
    const auto& bvh_nodes() const {
        return nodes_;
    }
    bool ready() const {
        return !nodes_.empty() && !shapes_.empty();
    }

    int add_material(const material& surface) {
        if (materials_.size() >= INT_MAX){
            return -1;
        }
        materials_.push_back(surface);
        return static_cast<int>(materials_.size() - 1);
    }

    int add_sphere(const point3& center, float radius, int id) {
        if (!valid_material(id) || !finite_point(center) || !std::isfinite(radius) ||
            radius <= 0 || shapes_.size() >= max_shapes){
                return -1;
        }
        shapes_.push_back(make_sphere(center, radius, id));
        nodes_.clear();
        return static_cast<int>(shapes_.size() - 1);
    }

    int add_sphere(const point3& center, float radius, const material& surface) {
        const int id = add_material(surface);
        if(id < 0){
            return -1;
        }
        const int result = add_sphere(center, radius, id);
        if(result < 0){
            materials_.pop_back();
        }
        return result;
    }

    // 只接受已在场景中的全局顶点编号
    int add_triangle(int a, int b, int c, int id){
        if (!valid_material(id) || !valid_vertex(a) || !valid_vertex(b) ||
            !valid_vertex(c) || shapes_.size() >= max_shapes){
                return -1;
        }
        shapes_.push_back(make_triangle(a, b, c, id));
        nodes_.clear();
        return static_cast<int>(shapes_.size() - 1);
    }

    bool add_mesh(const mesh& source, const std::vector<int>& ids) {
        const size_t count = source.triangle_count();
        if(!source.valid() || count == 0 || ids.size() != count ||
            count > max_shapes - shapes_.size() ||
            source.vertices.size() > static_cast<size_t>(INT_MAX) - vertices_.size()) {
            return false;
        }
        for(int id : ids){
            if(!valid_material(id)){
                return false;
            }
        }
        for(const vertex& v : source.vertices){
            if(!finite_point(v.position)){
                return false;
            }
        }

        // base 是新网格第一个顶点的全局编号
        const int base = static_cast<int>(vertices_.size());
        shapes_.reserve(shapes_.size() + count);
        vertices_.insert(vertices_.end(), source.vertices.begin(), source.vertices.end());
        for (size_t i = 0; i < count; ++i) {
            const size_t k = 3 * i;
            shapes_.push_back(make_triangle(base + source.indices[k],
                                            base + source.indices[k + 1],
                                            base + source.indices[k + 2], ids[i]));
        }
        nodes_.clear();
        return true;
    }

    bool build_acceleration() {
        nodes_.clear();
        if(shapes_.empty()){
            return false;
        }

        std::vector<aabb> bounds;
        bounds.reserve(shapes_.size());
        for (const shape& s : shapes_) {
            if(!valid_material(s.material_index)){
                return false;
            }
            if(s.type == TRIANGLE && (!valid_vertex(s.tri.i0) ||
                !valid_vertex(s.tri.i1) || !valid_vertex(s.tri.i2))){
                    return false;
            }
            bounds.push_back(shape_bbox(s, vertices_.data()));
        }

        std::vector<bvh_node> built;
        built.reserve(2 * shapes_.size() - 1);
        if(::build_bvh(built, shapes_, bounds, vertices_.data(), 0,
            static_cast<int>(shapes_.size())) != 0 || built.empty()){
            return false;
        }
        nodes_.swap(built);
        return true;
    }
};

#endif
