#pragma once

#include "../geometry/aabb.cuh"

// CPU 建树和 GPU 遍历共享的节点。索引相对数组起点，上传后无需修正指针。
struct bvh_node{
    aabb bbox;          // 整棵子树的包围盒
    int left;           // 左子节点索引；-1 表示叶子
    int right;          // 右子节点索引；-1 表示叶子
    int shape_start;    // 叶子：shapes 数组起始索引
    int shape_count;    // 叶子：包含几个 shape
    __host__ __device__ bvh_node()
    : bbox(),left(-1),right(-1),shape_start(0),shape_count(0){}
};
