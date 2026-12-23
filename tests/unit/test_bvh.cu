#include "../../src/acceleration/bvh_traversal.cuh"
#include <vector>
#include "../../src/gpu/cuda/device_scene.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <string>

// 一条测试射线在 GPU 上得到的两种求交结果。
// 材质编号为 -1 表示未命中任何图元。
struct bvh_test_result {
    int bvh_material = -1;
    int brute_material = -1;

    float bvh_t = 0.0f;
    float brute_t = 0.0f;

    // BVH 遍历过程中发生的栈溢出次数
    int stack_overflows = 0;
};

// 在 GPU 上对同一条射线分别执行 BVH 和暴力遍历。
// 当前测试每次启动一个线程，便于定位具体失败用例。
__global__ void test_bvh_kernel(
    hittable_list world,
    ray r,
    interval ray_t,
    bvh_test_result* output
) {
    bvh_test_result result{};

    hit_record bvh_rec{};
    hit_record brute_rec{};

    int primitive_tests = 0;
    int stack_overflows = 0;

    // ================= BVH 遍历 =================
    const bool bvh_hit = hit_bvh(
        world.bvh_nodes,
        world.count,
        world.objects,
        world.vertices,
        r,
        ray_t,
        bvh_rec,
        primitive_tests,
        stack_overflows
    );

    if (bvh_hit) {
        result.bvh_material = bvh_rec.material_index;
        result.bvh_t = bvh_rec.t;
    }

    result.stack_overflows = stack_overflows;

    // ================= 暴力遍历 =================

    // 清除局部场景视图中的 BVH 指针，
    // 让 hittable_list::hit 对所有图元进行顺序求交。
    world.bvh_nodes = nullptr;
    world.bvh_count = 0;

    const bool brute_hit = ::hit(
        world,
        r,
        ray_t,
        brute_rec
    );

    if (brute_hit) {
        result.brute_material = brute_rec.material_index;
        result.brute_t = brute_rec.t;
    }

    // 将两种结果一起写回 GPU 内存
    *output = result;
}

// 执行一条 GPU 测试射线，并与数学预期结果进行比较。
// expected_material 为 -1 时表示预期未命中。
bool check_bvh(
    const char* name,
    const hittable_list& world,
    bvh_test_result* device_result,
    const ray& r,
    interval ray_t,
    int expected_material,
    float expected_t,
    int expected_overflows = 0
) {
    // 当前只测试一条射线
    test_bvh_kernel<<<1, 1>>>(
        world,
        r,
        ray_t,
        device_result
    );

    // 检查 Kernel 是否成功启动
    cudaError_t error = cudaGetLastError();

    if (error != cudaSuccess) {
        std::fprintf(
            stderr,
            "[FAIL] %s: launch failed: %s\n",
            name,
            cudaGetErrorString(error)
        );

        return false;
    }

    // 等待 GPU 完成执行，并检查执行期间的错误
    error = cudaDeviceSynchronize();

    if (error != cudaSuccess) {
        std::fprintf(
            stderr,
            "[FAIL] %s: execution failed: %s\n",
            name,
            cudaGetErrorString(error)
        );

        return false;
    }
        // 将当前测试结果下载到 CPU
    bvh_test_result result{};

    error = cudaMemcpy(
        &result,
        device_result,
        sizeof(bvh_test_result),
        cudaMemcpyDeviceToHost
    );

    if (error != cudaSuccess) {
        std::fprintf(
            stderr,
            "[FAIL] %s: download failed: %s\n",
            name,
            cudaGetErrorString(error)
        );

        return false;
    }

    // 当前测试场景尺度较小，使用绝对误差进行比较
    constexpr float tolerance = 1e-4f;

    // 两种遍历必须命中预期的图元
    const bool material_ok =
        result.bvh_material == expected_material &&
        result.brute_material == expected_material;

    // 预期未命中时，交点参数没有实际意义
    const bool distance_ok =
        expected_material == -1 ||
        (
            std::fabs(result.bvh_t - expected_t) <= tolerance &&
            std::fabs(result.brute_t - expected_t) <= tolerance
        );

    // 正常场景不应溢出，深树用例必须触发一次暴力回退
    const bool stack_ok =
        result.stack_overflows == expected_overflows;

    const bool passed =
        material_ok && distance_ok && stack_ok;

    if (passed) {
        std::printf("[PASS] %s\n", name);
    }
    else {
        std::printf(
            "[FAIL] %s\n"
            "  Expected: material=%d, t=%.6f\n"
            "  BVH:      material=%d, t=%.6f\n"
            "  Brute:    material=%d, t=%.6f\n"
            "  Stack overflows: %d\n",
            name,
            expected_material,
            expected_t,
            result.bvh_material,
            result.bvh_t,
            result.brute_material,
            result.brute_t,
            result.stack_overflows
        );
    }

    return passed;
}

int main() {

    // ================= 构建测试场景 =================

    mesh test_mesh;
    scene_builder scene;

    // 三角形位于 Z = -2 平面
    test_mesh.vertices = {
        vertex(point3(0, 0, -2)),
        vertex(point3(2, 0, -2)),
        vertex(point3(0, 2, -2))
    };

    test_mesh.indices = {0, 1, 2};

    // 生成顶点法线
    test_mesh.compute_vertex_normals();

    // 为两个测试图元分配不同的材质编号
    const int triangle_mat = scene.add_material(
        make_lambertian(color(1, 0, 0))
    );

    const int sphere_mat = scene.add_material(
        make_lambertian(color(0, 1, 0))
    );

    // 添加三角形和球体
    if (!scene.add_mesh(test_mesh, {triangle_mat}) ||
        scene.add_sphere(
            point3(0.5f, 0.5f, -5.0f),
            1.0f,
            sphere_mat
        ) < 0) {

        std::fprintf(stderr, "Failed to create test scene.\n");
        return 1;
    }

    // 构建 CPU 端 BVH
    if (!scene.build_acceleration()) {
        std::fprintf(stderr, "BVH build failed.\n");
        return 1;
    }

    std::printf(
        "Shapes: %zu, BVH nodes: %zu\n\n",
        scene.shapes().size(),
        scene.bvh_nodes().size()
    );

        // ================= 上传 GPU 场景 =================

    // gpu_scene 持有场景显存，在离开作用域时自动释放
    device_scene gpu_scene;

    std::string error_message;

    if (!gpu_scene.upload(scene, error_message)) {

        std::fprintf(
            stderr,
            "Scene upload failed: %s\n",
            error_message.c_str()
        );

        return 1;
    }

    // 所有测试复用同一块结果显存
    bvh_test_result* device_result = nullptr;

    cudaError_t error = cudaMalloc(
        &device_result,
        sizeof(bvh_test_result)
    );

    if (error != cudaSuccess) {
        std::fprintf(
            stderr,
            "Result allocation failed: %s\n",
            cudaGetErrorString(error)
        );

        return 1;
    }

        // ================= 测试统计 =================

    int passed = 0;
    int failed = 0;

    // 封装重复的测试调用和结果统计
    auto run_test = [&](
        const char* name,
        const ray& r,
        interval range,
        int expected_material,
        float expected_t
    ) {
        const bool success = check_bvh(
            name,
            gpu_scene.view(),
            device_result,
            r,
            range,
            expected_material,
            expected_t
        );

        if (success) {
            ++passed;
        }
        else {
            ++failed;
        }
    };

    // 同时穿过三角形和球体的射线
    const ray center_ray(
        point3(0.5f, 0.5f, 0.0f),
        vec3(0, 0, -1)
    );

    const interval forward(0.001f, infinity);

        // 1. 三角形位于球体前方，应优先命中三角形
    run_test(
        "Nearest triangle",
        center_ray,
        forward,
        triangle_mat,
        2.0f
    );

    // 2. 排除三角形后，应命中球体前表面
    run_test(
        "Sphere front surface",
        center_ray,
        interval(2.1f, infinity),
        sphere_mat,
        4.0f
    );

    // 3. 排除球体前表面后，应命中后表面
    run_test(
        "Sphere back surface",
        center_ray,
        interval(4.1f, infinity),
        sphere_mat,
        6.0f
    );

    // 4. 射线长度不足
    run_test(
        "Ray too short",
        center_ray,
        interval(0.001f, 1.5f),
        -1,
        0.0f
    );

    // 5. 所有物体都位于有效区间之前
    run_test(
        "All intersections excluded",
        center_ray,
        interval(6.1f, infinity),
        -1,
        0.0f
    );

        // 6. 射线从球心出发
    run_test(
        "Origin inside sphere",
        ray(
            point3(0.5f, 0.5f, -5.0f),
            vec3(1, 0, 0)
        ),
        forward,
        sphere_mat,
        1.0f
    );

    // 7. 射线完全避开整个场景
    run_test(
        "Miss all primitives",
        ray(
            point3(10, 10, 0),
            vec3(0, 0, -1)
        ),
        forward,
        -1,
        0.0f
    );

    // 8. 仅在一个点接触三角形包围盒，并命中顶点 A
    run_test(
        "Triangle vertex contact",
        ray(
            point3(-1, 1, -1),
            vec3(1, -1, -1)
        ),
        forward,
        triangle_mat,
        1.0f
    );

    // 9. 非单位方向，验证交点参数 t 的计算
    run_test(
        "Non-normalized direction",
        ray(
            point3(0.5f, 0.5f, 0),
            vec3(0, 0, -2)
        ),
        forward,
        triangle_mat,
        1.0f
    );

    // 10. 右子树先出栈，沿右链向下时，所有左叶子都会留在栈里。
    // 复用场景包围盒，确保中心射线不会提前被剪枝。
    constexpr int depth = 64;
    std::vector<bvh_node> deep(2 * depth + 1);
    for (auto& node : deep) {
        node.bbox = scene.bvh_nodes()[0].bbox;
        node.shape_count = 1;
    }
    for (int i = 0; i < depth; ++i) {
        auto& parent = deep[2 * i];
        parent.left = 2 * i + 1;
        parent.right = 2 * i + 2;
        parent.shape_start = -1;
        parent.shape_count = 0;
    }
    deep.back().shape_start = 1;

    // 只替换局部视图的节点数组，图元和材质仍由 gpu_scene 持有。
    hittable_list deep_world = gpu_scene.view();
    deep_world.bvh_count = static_cast<int>(deep.size());
    const auto bytes = deep.size() * sizeof(bvh_node);
    bvh_node* device_nodes = nullptr;
    bool fallback_ok = false;
    if (cudaMalloc(&device_nodes, bytes) == cudaSuccess) {
        if (cudaMemcpy(device_nodes, deep.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess) {
            deep_world.bvh_nodes = device_nodes;
            fallback_ok = check_bvh("Stack overflow fallback", deep_world, device_result,
                                    center_ray, forward, triangle_mat, 2.0f, 1);
        }
        if (cudaFree(device_nodes) != cudaSuccess) fallback_ok = false;
    }
    if (fallback_ok) {
        ++passed;
    } else {
        std::fprintf(stderr, "Deep BVH test failed.\n");
        ++failed;
    }

        // ================= 释放测试资源 =================

    error = cudaFree(device_result);

    if (error != cudaSuccess) {
        std::fprintf(
            stderr,
            "Result release failed: %s\n",
            cudaGetErrorString(error)
        );

        return 1;
    }

    // gpu_scene 会在 main 退出时自动释放场景资源

    std::printf(
        "\n========== GPU BVH Tests ==========\n"
        "Passed: %d\n"
        "Failed: %d\n",
        passed,
        failed
    );

    // 任意测试失败都返回非零状态
    return failed == 0 ? 0 : 1;
}
