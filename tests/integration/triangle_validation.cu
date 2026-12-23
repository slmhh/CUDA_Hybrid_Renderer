#include "../common/triangle_grid.cuh"
#include "../../src/acceleration/bvh_traversal.cuh"
#include <memory>
#include <cmath>

namespace {
// 四个计数器只用于对照测试。每次验证前清零，结束后一次性读回。
struct validation_counts {
    unsigned long long bvh_tests;
    unsigned long long brute_tests;
    int mismatches;
    int stack_overflows;
};

// 每个 CUDA 线程负责一个像素：生成射线、求交并写入颜色。
__global__ void render_triangle(
    float3* output,
    int width,
    int height,
    const shape* objects,
    const vertex* vertices,
    const bvh_node* nodes,
    int object_count,
    validation_counts* counts
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    // 将像素坐标映射到相机前方的视平面。
    const float u = (2.0f * (x + 0.5f) / width) - 1.0f;
    const float v = 1.0f - (2.0f * (y + 0.5f) / height);

    // 相机位于原点，朝 -Z 方向观察。
    const ray r(point3(0.0f, 0.0f, 0.0f), vec3(u, v, -1.0f));

    // 先用 BVH 求最近交点。
    hit_record bvh_rec;
    int pixel_bvh_tests = 0;
    int pixel_brute_tests = 0;
    int pixel_stack_overflows = 0;
    const bool bvh_hit = hit_bvh(
        nodes,
        object_count,
        objects,
        vertices,
        r,
        interval(0.01f, infinity),
        bvh_rec,
        pixel_bvh_tests,
        pixel_stack_overflows
    );

    // 暴力遍历所有图元，作为正确性参考。
    hit_record brute_rec;
    bool brute_hit = false;
    float closest_so_far = infinity;

    for (int i = 0; i < object_count; ++i) {
        hit_record temp_rec;
        ++pixel_brute_tests;
        if (::hit(
                objects[i],
                vertices,
                r,
                interval(0.01f, closest_so_far),
                temp_rec
            )) {
            brute_hit = true;
            closest_so_far = temp_rec.t;
            brute_rec = temp_rec;
        }
    }

    // 两种方法命中状态不同，或最近交点距离差异过大，都算不一致。
    // 浮点计算允许很小的误差，所以距离比较使用容差。
    const float t_tolerance = 1e-4f;
    const bool hit_mismatch = (bvh_hit != brute_hit);
    const bool t_mismatch =
        bvh_hit &&
        brute_hit &&
        // 用正向条件判断误差，NaN 也会记为不一致。
        !(fabsf(bvh_rec.t - brute_rec.t) <= t_tolerance);

    if (hit_mismatch || t_mismatch) {
        atomicAdd(&counts->mismatches, 1);
    }

    atomicAdd(&counts->bvh_tests, static_cast<unsigned long long>(pixel_bvh_tests));
    atomicAdd(&counts->brute_tests, static_cast<unsigned long long>(pixel_brute_tests));
    atomicAdd(&counts->stack_overflows, pixel_stack_overflows);

    // 输出 BVH 的命中掩码，便于跨版本逐像素比较。
    const bool hit_anything = bvh_hit;

    const float3 color = hit_anything
        ? make_float3(1.0f, 0.0f, 0.0f)  // 命中：红色
        : make_float3(0.0f, 0.0f, 0.0f); // 未命中：黑色

    output[y * width + x] = color;
}

} // namespace

// 这里只借用场景视图和帧缓冲，拥有它们的对象在 main 中存活。
bool validate_bvh(
    const hittable_list& world, device_framebuffer& frame,
    dim3 grid, dim3 block
) {
    validation_counts* raw = nullptr;
    if (!cuda_ok(cudaMalloc(&raw, sizeof(*raw)), "Allocate counters")) {
        return false;
    }

    // 在任何提前返回的路径上都释放计数器显存。
    auto release = [](validation_counts* p) noexcept {
        cuda_ok(cudaFree(p), "Free counters");
    };
    std::unique_ptr<validation_counts, decltype(release)> counters(raw, release);
    if (!cuda_ok(cudaMemset(counters.get(), 0, sizeof(*raw)), "Reset counters")) {
        return false;
    }

    render_triangle<<<grid, block>>>(
        frame.data(), frame.width(), frame.height(),
        world.objects, world.vertices, world.bvh_nodes, world.count, counters.get()
    );
    if (!cuda_ok(cudaGetLastError(), "Launch validation") ||
        !cuda_ok(cudaDeviceSynchronize(), "Execute validation")) {
        return false;
    }

    validation_counts counts{};
    if (!cuda_ok(cudaMemcpy(&counts, counters.get(), sizeof(counts),
                            cudaMemcpyDeviceToHost), "Download counters")) {
        return false;
    }

    // 暴力遍历必须让每条射线检查每个图元。
    const auto expected =
        static_cast<unsigned long long>(frame.pixel_count()) * world.count;
    std::printf("BVH / brute-force mismatches: %d\n", counts.mismatches);
    std::printf("BVH stack overflows: %d\n", counts.stack_overflows);
    std::printf("BVH primitive tests: %llu\n", counts.bvh_tests);
    std::printf("Brute-force primitive tests: %llu\n", counts.brute_tests);

    if (counts.brute_tests > 0) {
        const double ratio = static_cast<double>(counts.bvh_tests) / counts.brute_tests;
        std::printf("Primitive-test reduction: %.2f%%\n", 100.0 * (1.0 - ratio));
    }

    // 固定网格一定有命中。额外检查 BVH 遍历确实到达了叶子。
    const bool passed =
        counts.mismatches == 0 && counts.stack_overflows == 0 &&
        counts.brute_tests == expected && counts.bvh_tests > 0;
    std::printf("BVH validation: %s\n", passed ? "PASSED" : "FAILED");
    return passed;
}
