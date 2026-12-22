#ifndef BVH_CUH
#define BVH_CUH

#include"../geometry/shape.cuh"
#include"../geometry/aabb.cuh"
#include"../geometry/interval.cuh"
#include"../geometry/hitrecord.cuh"
#include"../gpu/cuda/useful.cuh"
#include <algorithm>
#include <cstdio>
#include <vector>

const int STACK_DEPTH = 64;

struct bvh_node{
    aabb bbox;          
    int left;           // 左子节点索引；-1 表示叶子
    int right;          // 右子节点索引；-1 表示叶子
    int shape_start;    // 叶子：shapes 数组起始索引
    int shape_count;    // 叶子：包含几个 shape；内部节点为 0
    __host__ __device__ bvh_node()
    : bbox(),left(-1),right(-1),shape_start(0),shape_count(0){}
};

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

inline int build_bvh(std::vector<bvh_node>& nodes,
              std::vector<shape>&    shapes,
              std::vector<aabb>&     bboxes,
              const vertex* vertices,
              int start,int end){
    
    if(start >= end){
        printf("ERROR: build_bvh start=%d >= end=%d\n", start, end);
        return -1;
    }
    
    int node_idx = (int)nodes.size();
    nodes.push_back(bvh_node());
    
    // 计算这段的包围盒
    aabb bbox = aabb::empty;
    for(int i = start;i < end;i++){
        bbox = aabb(bbox,bboxes[i]);
    }
    nodes[node_idx].bbox = bbox;

    int count = end - start;
    if(count == 1){
        nodes[node_idx].left = -1;
        nodes[node_idx].right = -1;
        nodes[node_idx].shape_start = start;
        nodes[node_idx].shape_count = 1;
        return node_idx;
    }

    // 2 个图元：直接按最长轴比较，不用 SAH
    if(count == 2){
        int axis = bbox.longest_axis();
        if(bboxes[start].axis(axis).min > bboxes[start + 1].axis(axis).min){
            std::swap(shapes[start], shapes[start + 1]);
            std::swap(bboxes[start], bboxes[start + 1]);
        }
        int left_idx = build_bvh(nodes,shapes,bboxes,vertices,start,start + 1);
        int right_idx = build_bvh(nodes,shapes,bboxes,vertices,start + 1,end);
        nodes[node_idx].left        = left_idx;
        nodes[node_idx].right       = right_idx;
        nodes[node_idx].shape_start = -1;
        nodes[node_idx].shape_count = 0;
        return node_idx;
    }

    // SAH,对每个轴分桶
    const int NUM_BINS = 12;

    struct Bin{
        aabb bbox;
        int count;
        Bin() : bbox(aabb::empty),count(0) {}
    };

    float best_cost = infinity;
    int   best_axis = -1;
    int   best_split = -1;

    for(int axis = 0;axis < 3;axis++){
        float axis_min = bbox.axis(axis).min;
        float axis_max = bbox.axis(axis).max;
        float extent   = axis_max - axis_min;
        if(extent < 1e-8f){
            continue;
        }
        
        float inv_extent = 1.0f / extent;
        Bin bins[NUM_BINS];

        for(int i = start;i < end;i++){
            float centroid = (bboxes[i].axis(axis).min + bboxes[i].axis(axis).max) * 0.5;
            // 映射到[0, NUM_BINS - 1]上,除以 extent 的目的是归一化
            int b = (int)((centroid - axis_min) * inv_extent * NUM_BINS);
            if(b < 0){
                b = 0;
            }
            else if(b >= NUM_BINS){
                b = NUM_BINS - 1;
            }
            bins[b].bbox = aabb(bins[b].bbox,bboxes[i]);
            bins[b].count++;
        }

        // 每个轴计算前缀包围盒和数量
        float left_area[NUM_BINS];
        int   left_count[NUM_BINS];
        {
            aabb acc = aabb::empty;
            int n = 0;
            for(int i = 0;i < NUM_BINS;i++){
                acc = aabb(acc,bins[i].bbox);
                n += bins[i].count;
                left_area[i] = acc.surface_area();
                left_count[i] = n;
            }
        }

        // 每个轴计算后缀包围盒和数量
        float right_area[NUM_BINS];
        int   right_count[NUM_BINS];
        {
            aabb acc = aabb::empty;
            int n = 0;
            for(int i = NUM_BINS - 1;i >= 0;i--){
                acc = aabb(acc,bins[i].bbox);
                n += bins[i].count;
                right_area[i] = acc.surface_area();
                right_count[i] = n;
            }
        }

        // 枚举切分点，算代价
        for(int i = 0;i < NUM_BINS - 1;i++){
            if(left_count[i] == 0 || right_count[i + 1] == 0){
                continue;
            }
            float cost = left_area[i] * left_count[i] + right_area[i + 1] * right_count[i + 1];
            if(cost < best_cost){
                best_cost = cost;
                best_axis = axis;
                best_split = i;
            }
        }
    }

    // 回退：所有轴都退化，用中位数。保证递归不会死循环。
    if(best_axis < 0){
        best_axis = bbox.longest_axis();
        std::sort(shapes.begin() + start,shapes.begin() + end,
                [best_axis,vertices](const shape& a,const shape& b){
                    return shape_bbox(a,vertices).axis(best_axis).min < shape_bbox(b,vertices).axis(best_axis).min;
                });
        int mid = start + count / 2;
        for(int i = start;i < end;i++){
            bboxes[i] = shape_bbox(shapes[i],vertices);
        }
        int left_idx = build_bvh(nodes,shapes,bboxes,vertices,start,mid);
        int right_idx = build_bvh(nodes,shapes,bboxes,vertices,mid,end);
        nodes[node_idx].left = left_idx;
        nodes[node_idx].right = right_idx;
        nodes[node_idx].shape_start = -1;
        nodes[node_idx].shape_count = 0;
        return node_idx;
    }

    // 按最优切分重排
    float axis_min = bbox.axis(best_axis).min;
    float extent = bbox.axis(best_axis).max - axis_min;
    float inv_extent = 1.0f / extent;
    auto bin_of = [&](const shape& s) -> int {
        aabb b = shape_bbox(s,vertices);
        float c = (b.axis(best_axis).min  + b.axis(best_axis).max) * 0.5f;
        int bin = (int)((c - axis_min) * inv_extent * NUM_BINS);
        if(bin < 0){
            bin = 0;
        }
        if(bin >= NUM_BINS){
            bin = NUM_BINS - 1;
        }
        return bin;
    };

    auto it = std::partition(shapes.begin() + start,shapes.begin() + end,[&](const shape& s){
        return bin_of(s) <= best_split;
    });
    int mid = (int)(it - shapes.begin());
    // 防御性回退：partition 把全部放一边
    if(mid == start || mid == end){
        mid = start + count / 2;
        std::sort(shapes.begin() + start,shapes.begin() + end,
                [best_axis,vertices](const shape& a,const shape& b){
                    return shape_bbox(a,vertices).axis(best_axis).min < shape_bbox(b,vertices).axis(best_axis).min;
                });
    }
    for(int i = start;i < end;i++){
        bboxes[i] = shape_bbox(shapes[i],vertices);
    }
    int left_idx = build_bvh(nodes,shapes,bboxes,vertices,start,mid);
    int right_idx = build_bvh(nodes,shapes,bboxes,vertices,mid,end);
    nodes[node_idx].left = left_idx;
    nodes[node_idx].right = right_idx;
    nodes[node_idx].shape_start = -1;
    nodes[node_idx].shape_count = 0;
    return node_idx;
}
#endif