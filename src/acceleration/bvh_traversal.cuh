#pragma once

#include "bvh_node.cuh"
#include "../geometry/shape.cuh"
#include "../geometry/interval.cuh"
#include "../geometry/hitrecord.cuh"
#include "../geometry/ray.cuh"

__host__ __device__ inline bool hit_bvh(
    const bvh_node* __restrict__ nodes,
    int shape_count,
    const shape* __restrict__ shapes,
    const vertex* vertices,
    const ray& r,
    interval ray_t,
    hit_record& rec,
    int& primitive_tests,
    int& stack_overflows
){
    constexpr int STACK_DEPTH = 64;
    int stack[STACK_DEPTH];
    int top = 0;
    stack[top++] = 0; // 根节点

    bool hit_anything = false;
    float closest = ray_t.max;

    while(top > 0){
        int idx = stack[--top];
        const bvh_node& node = nodes[idx];

        if(!node.bbox.hit(r,interval(ray_t.min,closest))){
            continue;
        }

        if(node.left < 0){
            for(int i = 0;i < node.shape_count;i++){
                hit_record temp;
                ++primitive_tests;
                if(hit(shapes[node.shape_start + i],vertices,r,interval(ray_t.min,closest),temp)){
                    hit_anything = true;
                    closest = temp.t;
                    rec = temp;
                }
            }
        }
        else{
            // 压入两个子节点前检查容量，空间不足时从原区间重新遍历所有图元
            if (top + 2 > STACK_DEPTH) {
                ++stack_overflows;

                bool fallback_hit = false;
                float fallback_closest = ray_t.max;

                for (int i = 0; i < shape_count; ++i) {
                    hit_record temp;
                    ++primitive_tests;

                    if (hit(
                            shapes[i],
                            vertices,
                            r,
                            interval(ray_t.min, fallback_closest),
                            temp
                        )) {
                        fallback_hit = true;
                        fallback_closest = temp.t;
                        rec = temp;
                    }
                }

                return fallback_hit;
            }

            stack[top++] = node.left;
            stack[top++] = node.right;
        }
    }

    return hit_anything;
}
