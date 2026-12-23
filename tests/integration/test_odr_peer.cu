#include "../../src/rendering/path_tracer/renderer.cuh"
#include "../../src/loading/mesh_converter.cuh"
#include "../../src/loading/material_converter.cuh"

// 提供另一个独立编译单元中的地址，便于检查头文件的链接行为。
const aabb* peer_empty_box() { return &aabb::empty; }
