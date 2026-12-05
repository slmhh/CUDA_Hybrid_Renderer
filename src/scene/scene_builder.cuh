#ifndef SCENE_BUILDER_CUH
#define SCENE_BUILDER_CUH

#include "../geometry/shape.cuh"
#include "../geometry/mesh.cuh"
#include "../materials/material.cuh"
#include "../acceleration/bvh.cuh"

#include<vector>
#include<cstddef>

// CPU 端的场景构建器，集中保存图元和材质
struct scene_builder{
    std::vector<shape> shapes;
    std::vector<material> materials;
    std::vector<aabb> shape_bounds;
    std::vector<bvh_node> bvh_nodes;

    // 注册材质，返回它在材质数组中的编号
    int add_material(const material& surface){
        materials.push_back(surface);
        return static_cast<int>(materials.size()) - 1;
    }

    // 用已有材质编号创建球体，多个图元可以共用同一个材质
    int add_sphere(
        const point3& center,
        float radius,
        int material_index
    ){
        if(material_index < 0 || material_index >= static_cast<int>(materials.size())){
            return -1;
        }

        shapes.push_back(make_sphere(center,radius,material_index));
        return static_cast<int>(shapes.size()) - 1;
    }

    // 直接传材质创建球体
    int add_sphere(
        const point3& center,
        float radius,
        const material& surface
    ){
        const int material_index = add_material(surface);
        return add_sphere(center,radius,material_index);
    }

    // 三角形使用顶点数组中的索引，并关联一个已有材质
    int add_triangle(
        int i0,
        int i1,
        int i2,
        int material_index
    ){
        if(material_index < 0 || material_index >= static_cast<int>(materials.size())){
            return -1;
        }

        shapes.push_back(make_triangle(i0,i1,i2,material_index));
        return static_cast<int>(shapes.size()) - 1;
    }

    // 将网格中的每个三角形加入场景，并按三角形指定材质编号
    bool add_mesh(
        const mesh& source_mesh,
        const std::vector<int>& triangle_material_indices
    ){
        if(!source_mesh.valid() || 
            triangle_material_indices.size() != source_mesh.triangle_count()){
                return false;
        }

        for(int material_index : triangle_material_indices){
            if(material_index < 0 || material_index >= static_cast<int>(materials.size())){
                return false;
            }
        }

        shapes.reserve(shapes.size() + source_mesh.triangle_count());

        for(size_t triangle_index = 0;triangle_index < source_mesh.triangle_count();triangle_index++){
            const size_t offset = triangle_index * 3;
            shapes.push_back(make_triangle(
                source_mesh.indices[offset],
                source_mesh.indices[offset + 1],
                source_mesh.indices[offset + 2],
                triangle_material_indices[triangle_index]
            ));
        }
        return true;
    }

    bool build_acceleration(const vertex* vertices){
        if(vertices == nullptr || shapes.empty()){
            return false;
        }

        shape_bounds.clear();
        bvh_nodes.clear();

        shape_bounds.reserve(shapes.size());
        for(const shape& object : shapes){
            shape_bounds.push_back(shape_bbox(object,vertices));
        }

        bvh_nodes.reserve(shapes.size() * 2);

        const int root_index = ::build_bvh(
            bvh_nodes,
            shapes,
            shape_bounds,
            vertices,
            0,
            static_cast<int>(shapes.size())
        );

        return root_index == 0 && !bvh_nodes.empty();
    }
};

#endif