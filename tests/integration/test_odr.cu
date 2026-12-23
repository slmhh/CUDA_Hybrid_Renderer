#include "../../src/rendering/path_tracer/renderer.cuh"
#include "../../src/loading/mesh_converter.cuh"
#include "../../src/loading/material_converter.cuh"
#include <cstdio>

// 两个编译单元必须引用同一个 C++17 inline 静态对象。
const aabb* peer_empty_box();
int main() {
    const bool ok = peer_empty_box() == &aabb::empty;
    std::puts(ok ? "PASS: shared AABB identity" : "FAIL: distinct objects");
    return ok ? 0 : 1;
}
