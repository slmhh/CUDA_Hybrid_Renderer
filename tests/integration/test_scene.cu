#include "../../src/gpu/cuda/device_scene.cuh"
#include "../../src/gpu/cuda/device_framebuffer.cuh"
#include <cstdio>
#include <string>
#include <vector>

// 两个网格都从局部顶点 0 开始，分别放到画面两侧。
mesh make_mesh(float x, float z) {
    mesh m;
    m.vertices = {point3(x-1,-1,z), point3(x+1,-1,z), point3(x,1,z)};
    m.indices = {0,1,2};
    m.compute_vertex_normals();
    return m;
}

// 从左右两侧发射射线，检查 GPU 实际命中的材质和距离。
__global__ void probe(hittable_list world, float3* out) {
    const int i = threadIdx.x;
    const ray r(point3(i == 0 ? -2 : 2, 0, 0), vec3(0,0,-1));
    hit_record rec{};
    const bool found = hit(world, r, interval(0.001f, infinity), rec);
    out[i] = found ? make_float3(1, rec.material_index, rec.t) : make_float3(0,-1,0);
}

bool check_gpu(const device_scene& gpu, bool spheres_only = false) {
    device_framebuffer frame;
    std::string error;
    std::vector<float3> data;
    if (!frame.resize(2, 1, error)) return false;
    probe<<<1, 2>>>(gpu.view(), frame.data());
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
        !frame.download(data, error)) return false;
    return data[0].x == 1 && data[0].y == 0 && data[0].z == 2 &&
           (spheres_only ? data[1].x == 0 :
            data[1].x == 1 && data[1].y == 1 && data[1].z == 4);
}

int main() {
    int failed = 0;
    auto check = [&](const char* name, bool ok) {
        std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
        if (!ok) ++failed;
    };
    scene_builder scene;
    device_scene gpu;
    std::string error;
    check("empty scene", !scene.build_acceleration() && !gpu.upload(scene, error));
    const int a = scene.add_material(material{});
    const int b = scene.add_material(material{});
    mesh left = make_mesh(-2, -2);
    mesh right = make_mesh(2, -4);
    check("two local meshes", scene.add_mesh(left,{a}) && scene.add_mesh(right,{b}));
    check("global indices", scene.vertices().size() == 6 && scene.shapes().size() == 2 &&
          scene.shapes()[1].tri.i0 == 3 && scene.shapes()[1].tri.i2 == 5);

    // 原始网格可以销毁，场景拥有自己的顶点。
    left = {};
    right = {};
    check("build and upload", scene.build_acceleration() && gpu.upload(scene, error));
    if (failed) return 1;
    check("GPU mesh hits", check_gpu(gpu));

    mesh bad = make_mesh(0, -3);
    check("material count", !scene.add_mesh(bad, {}));
    check("invalid material", !scene.add_mesh(bad, {-1}) && !scene.add_mesh(bad, {2}));
    bad.indices[2] = 3;
    check("local index out of range", !scene.add_mesh(bad, {a}));
    bad.indices[2] = -1;
    check("negative index", !scene.add_mesh(bad, {b}));
    check("global index out of range", scene.add_triangle(0,1,6,a) < 0);
    check("invalid sphere", scene.add_sphere(point3(), 0, material{}) < 0);
    check("no partial insertion", scene.ready() && scene.vertices().size() == 6 &&
          scene.shapes().size() == 2 && scene.materials().size() == 2);

    check("geometry invalidates BVH", scene.add_sphere(point3(8,0,-2),1,a) >= 0 &&
          !scene.ready() && !gpu.upload(scene,error) && !error.empty());
    check("old GPU scene survives rejection", gpu.view().count == 2 && check_gpu(gpu));
    check("rebuild", scene.build_acceleration() && gpu.upload(scene,error) &&
          gpu.view().count == 3 && check_gpu(gpu));

    scene_builder spheres;
    spheres.add_sphere(point3(-2,0,-3), 1, material{});
    check("sphere-only GPU scene", spheres.build_acceleration() &&
          gpu.upload(spheres,error) && gpu.view().vertices == nullptr && check_gpu(gpu,true));
    return failed == 0 ? 0 : 1;
}
