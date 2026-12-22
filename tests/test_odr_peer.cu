#include "../src/rendering/path_tracer/renderer.cuh"
#include "../src/loading/obj_mesh_loader.cuh"
#include "../src/loading/obj_material_loader.cuh"

// 提供另一个独立编译单元中的地址，便于检查头文件的链接行为。
const aabb* peer_empty_box() { return &aabb::empty; }
