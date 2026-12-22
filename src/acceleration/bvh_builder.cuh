#pragma once

#include "bvh_node.cuh"
#include "../geometry/shape.cuh"
#include <vector>

// 在 CPU 上为 [start, end) 追加节点，返回子树根索引，空区间返回 -1。
// 用于 hit_bvh 的整棵树应从空 nodes 开始构建，保证根索引为 0。
int build_bvh(std::vector<bvh_node>& nodes,
              std::vector<shape>& shapes,
              std::vector<aabb>& bboxes,
              const vertex* vertices,
              int start, int end);
