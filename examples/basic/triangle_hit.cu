#include "../../src/geometry/shape.cuh"
#include "../../src/geometry/mesh.cuh"
#include "../../src/acceleration/bvh.cuh"
#include "../../src/gpu/cuda/cuda_timer.cuh"
#include "../../src/gpu/cuda/device_framebuffer.cuh"
#include "../../src/gpu/cuda/device_scene.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

// 四个计数器只用于对照测试。每次验证前清零，结束后一次性读回。
struct validation_counts {
    unsigned long long bvh_tests;
    unsigned long long brute_tests;
    int mismatches;
    int stack_overflows;
};

// 保留具体的失败阶段，避免把 CUDA 错误误报成零次不一致。
bool cuda_ok(cudaError_t error, const char* stage) {
    if (error == cudaSuccess) {
        return true;
    }
    std::fprintf(stderr, "%s: %s\n", stage, cudaGetErrorString(error));
    return false;
}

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

__global__ void benchmark_render(
    float3* output,
    int width,
    int height,
    const shape* objects,
    const vertex* vertices,
    const bvh_node* nodes,
    int object_count,
    bool use_bvh
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const float u = (2.0f * (x + 0.5f) / width) - 1.0f;
    const float v = 1.0f - (2.0f * (y + 0.5f) / height);
    const ray r(point3(0.0f, 0.0f, 0.0f), vec3(u, v, -1.0f));

    hit_record rec;
    bool hit_anything = false;

    if (use_bvh) {
        int pixel_bvh_tests = 0;
        int pixel_stack_overflows = 0;
        hit_anything = hit_bvh(
            nodes,
            object_count,
            objects,
            vertices,
            r,
            interval(0.01f, infinity),
            rec,
            pixel_bvh_tests,
            pixel_stack_overflows
        );
    } else {
        float closest_so_far = infinity;

        for (int i = 0; i < object_count; ++i) {
            hit_record temp_rec;

            if (::hit(
                    objects[i],
                    vertices,
                    r,
                    interval(0.01f, closest_so_far),
                    temp_rec
                )) {
                hit_anything = true;
                closest_so_far = temp_rec.t;
                rec = temp_rec;
            }
        }
    }

    output[y * width + x] = hit_anything
        ? make_float3(1.0f, 0.0f, 0.0f)
        : make_float3(0.0f, 0.0f, 0.0f);
}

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

// 两种遍历使用同一组射线和计时边界。验证统计和图像读回都在计时区间外。
bool benchmark_bvh(
    const hittable_list& world, device_framebuffer& frame,
    dim3 grid, dim3 block
) {
    constexpr int warmup_iterations = 1;
    constexpr int timed_iterations = 2;
    constexpr int benchmark_rounds = 3;
    static_assert(benchmark_rounds % 2 == 1, "Median needs an odd round count");

    cuda_timer timer;
    auto launch = [&](bool use_bvh) {
        benchmark_render<<<grid, block>>>(
            frame.data(), frame.width(), frame.height(),
            world.objects, world.vertices, world.bvh_nodes, world.count, use_bvh
        );
        return cuda_ok(cudaGetLastError(), use_bvh ? "Launch BVH" : "Launch brute force");
    };

    for (int i = 0; i < warmup_iterations; ++i) {
        if (!launch(true) || !launch(false)) {
            return false;
        }
    }
    if (!cuda_ok(cudaDeviceSynchronize(), "Execute warmup")) {
        return false;
    }

    // elapsed_ms 内部会同步结束事件，这里无需再额外同步设备。
    auto measure = [&](bool use_bvh, float& average_ms) {
        if (!cuda_ok(timer.start(), "Start timer")) {
            return false;
        }
        for (int i = 0; i < timed_iterations; ++i) {
            if (!launch(use_bvh)) {
                return false;
            }
        }

        float total_ms = 0.0f;
        if (!cuda_ok(timer.stop(), "Stop timer") ||
            !cuda_ok(timer.elapsed_ms(total_ms), "Read timer")) {
            return false;
        }
        if (!std::isfinite(total_ms) || total_ms <= 0.0f) {
            std::fprintf(stderr, "Invalid CUDA time: %.6f ms\n", total_ms);
            return false;
        }
        average_ms = total_ms / timed_iterations;
        return true;
    };

    std::array<float, benchmark_rounds> bvh_times{}, brute_times{};
    for (int round = 0; round < benchmark_rounds; ++round) {
        if (!measure(true, bvh_times[round]) || !measure(false, brute_times[round])) {
            return false;
        }
        std::printf("Round %d: BVH %.4f ms, brute force %.4f ms\n",
                    round + 1, bvh_times[round], brute_times[round]);
    }

    std::sort(bvh_times.begin(), bvh_times.end());
    std::sort(brute_times.begin(), brute_times.end());
    const float bvh_ms = bvh_times[benchmark_rounds / 2];
    const float brute_ms = brute_times[benchmark_rounds / 2];
    std::printf("BVH median kernel time: %.4f ms\n", bvh_ms);
    std::printf("Brute-force median kernel time: %.4f ms\n", brute_ms);
    std::printf("Median kernel speedup: %.2fx\n", brute_ms / bvh_ms);
    return true;
}

// 计时用的 Kernel 会覆盖帧缓冲，所以先保存验证阶段的 BVH 图像。
bool save_image(const device_framebuffer& frame, const char* path) {
    std::vector<float3> pixels;
    std::string error;
    if (!frame.download(pixels, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return false;
    }

    std::ofstream file(path);
    if (!file) {
        std::fprintf(stderr, "Cannot open %s\n", path);
        return false;
    }

    file << "P3\n" << frame.width() << ' ' << frame.height() << "\n255\n";
    for (const float3& pixel : pixels) {
        file << static_cast<int>(255.99f * pixel.x) << ' '
             << static_cast<int>(255.99f * pixel.y) << ' '
             << static_cast<int>(255.99f * pixel.z) << '\n';
    }

    file.close();
    if (!file) {
        std::fprintf(stderr, "Cannot write %s\n", path);
        return false;
    }
    std::printf("已生成 %s\n", path);
    return true;
}

} // namespace

int main() {
    // 日常开发配置；正式基准时再提高分辨率和图元数量。
    constexpr int width = 256;
    constexpr int height = 256;

    std::cout << "width = " << width << "\n";
    std::cout << "height = " << height << "\n";
    // 三角形网格的总图元数。可设为 1000 或 5000。
    constexpr int target_primitive_count = 500;
    std::cout << "target_primitive_count = " << target_primitive_count << "\n";

    mesh mesh_data;

    // 用 target_primitive_count 个三角形铺成平面网格。
    // 每个小方格最多由两个共边三角形组成。
    const int quad_count = (target_primitive_count + 1) / 2;

    int columns = 1;
    while (columns * columns < quad_count) {
        ++columns;
    }

    const int rows = (quad_count + columns - 1) / columns;
    const float cell_width = 7.0f / columns;
    const float cell_height = 4.0f / rows;
    const float z = -8.0f;

    // 每个网格顶点只存一次；相邻方格通过索引共享边界顶点。
    mesh_data.vertices.reserve(static_cast<size_t>(rows + 1) * (columns + 1));
    for (int row = 0; row <= rows; ++row) {
        for (int col = 0; col <= columns; ++col) {
            const float x = -3.5f + col * cell_width;
            const float y = -2.0f + row * cell_height;
            mesh_data.vertices.push_back(point3(x, y, z));
        }
    }

    // 网格坐标转成 vertices 数组下标。
    auto vertex_index = [columns](int row, int col) {
        return row * (columns + 1) + col;
    };

    mesh_data.indices.reserve(static_cast<size_t>(target_primitive_count) * 3);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < columns; ++col) {
            if (static_cast<int>(mesh_data.indices.size() / 3) >= target_primitive_count) {
                break;
            }

            const int i00 = vertex_index(row, col);
            const int i10 = vertex_index(row, col + 1);
            const int i11 = vertex_index(row + 1, col + 1);
            const int i01 = vertex_index(row + 1, col);

            // 第一个三角形：左下、右下、右上。
            mesh_data.indices.push_back(i00);
            mesh_data.indices.push_back(i10);
            mesh_data.indices.push_back(i11);

            // 第二个三角形：左下、右上、左上。
            if (static_cast<int>(mesh_data.indices.size() / 3) < target_primitive_count) {
                mesh_data.indices.push_back(i00);
                mesh_data.indices.push_back(i11);
                mesh_data.indices.push_back(i01);
            }
        }
    }

    // 完整验证一次索引数据，避免 get_triangle 对每个面重复扫描。
    if (!mesh_data.valid()) {
        std::fprintf(stderr, "Mesh 顶点索引无效\n");
        return 1;
    }
    mesh_data.compute_vertex_normals();

    // 网格共享同一材质。这里仅测试几何，材质编号供场景接口使用。
    scene_builder scene;
    const int material_id = scene.add_material(material{});
    const std::vector<int> material_ids(mesh_data.triangle_count(), material_id);
    if (mesh_data.triangle_count() != target_primitive_count ||
        !scene.add_mesh(mesh_data, material_ids) ||
        !scene.build_acceleration(mesh_data.vertices.data())) {
        std::fprintf(stderr, "Failed to build triangle grid or BVH.\n");
        return 1;
    }

    // 所有权保留到 main 退出，提前返回时也能自动释放场景和图像显存。
    device_scene gpu_scene;
    device_framebuffer frame;
    std::string error;
    if (!gpu_scene.upload(scene, mesh_data, error) ||
        !frame.resize(width, height, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }

    constexpr int block_size = 16;
    const dim3 block(block_size, block_size);
    const dim3 grid(
        (width + block_size - 1) / block_size,
        (height + block_size - 1) / block_size
    );

    // 失败时停止后续步骤，避免为错误结果报告加速比。
    if (!validate_bvh(gpu_scene.view, frame, grid, block) ||
        !save_image(frame, "triangle_hit.ppm") ||
        !benchmark_bvh(gpu_scene.view, frame, grid, block)) {
        return 1;
    }
    return 0;
}
