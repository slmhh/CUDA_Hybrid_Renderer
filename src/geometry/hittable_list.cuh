#ifndef HITTABLE_LIST_CUH
#define HITTABLE_LIST_CUH

#include "hitrecord.cuh"
#include "shape.cuh"
#include "aabb.cuh"
#include "../acceleration/bvh_traversal.cuh"
#include "../materials/material.cuh"

struct hittable_list{
    const shape* objects;
    const material* materials;
    const vertex* vertices;
    int count;
    int material_count;
    
    const bvh_node* bvh_nodes;
    int bvh_count;

    __host__ __device__ hittable_list()
        : objects(nullptr),materials(nullptr),vertices(nullptr),count(0),material_count(0),bvh_nodes(nullptr),bvh_count(0) {}
};

__host__ __device__ inline bool hit(const hittable_list& world,
                                    const ray& r,
                                    interval ray_t,
                                    hit_record& rec) {
    if(world.bvh_nodes != nullptr){
        // 当前接口要求统计引用；hittable_list 暂不向外暴露这两个计数。
        int primitive_tests = 0;
        int stack_overflows = 0;
        return hit_bvh(
            world.bvh_nodes,
            world.count,
            world.objects,
            world.vertices,
            r,
            ray_t,
            rec,
            primitive_tests,
            stack_overflows
        );
    }
    
    hit_record temp_rec;
    bool hit_anything = false;
    float closest_so_far = ray_t.max;

    for (int i = 0; i < world.count; i++) {
        if (hit(world.objects[i],world.vertices,r, interval(ray_t.min, closest_so_far), temp_rec)) {
            hit_anything = true;
            closest_so_far = temp_rec.t;
            rec = temp_rec;
        }
    }
    return hit_anything;
}
#endif