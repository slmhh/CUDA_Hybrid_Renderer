#include "../../src/geometry/shape.cuh"
#include "../../src/geometry/mesh.cuh"
#include "../../src/acceleration/bvh.cuh"

#include <iostream>
#include <cstdio>
#include <vector>

// 每个 CUDA 线程负责一个像素：生成射线、求交并写入颜色。
__global__ void render_triangle(
    float3* output,
    int width,
    int height,
    const shape* objects,
    const vertex* vertices,
    const bvh_node* nodes,
    int object_count,
    int* mismatch_count,
    unsigned long long* bvh_primitive_tests,
    unsigned long long* brute_primitive_tests,
    int* stack_overflow_count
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
        fabsf(bvh_rec.t - brute_rec.t) > t_tolerance;

    if (hit_mismatch || t_mismatch) {
        atomicAdd(mismatch_count, 1);
    }

    
    atomicAdd(bvh_primitive_tests, pixel_bvh_tests);
    atomicAdd(brute_primitive_tests, pixel_brute_tests);
    atomicAdd(stack_overflow_count, pixel_stack_overflows);

    // 暂时仍用 BVH 结果决定像素颜色。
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

int main() {
    // 日常开发配置；正式基准时再提高分辨率和图元数量。
    constexpr int width = 256;
    constexpr int height = 256;
    const size_t pixel_count = static_cast<size_t>(width) * height;
    const size_t image_bytes = pixel_count * sizeof(float3);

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
    mesh_data.vertices.reserve(static_cast<std::size_t>(rows + 1) * (columns + 1));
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

    mesh_data.indices.reserve(static_cast<std::size_t>(target_primitive_count) * 3);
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

    // shape 中的三角形只保存顶点索引，不复制顶点位置。
    std::vector<shape> host_objects;
    host_objects.reserve(mesh_data.triangle_count());
    for (std::size_t i = 0; i < mesh_data.triangle_count(); ++i) {
        const std::size_t offset = i * 3;
        host_objects.push_back(
            make_triangle(
                mesh_data.indices[offset],
                mesh_data.indices[offset + 1],
                mesh_data.indices[offset + 2],
                0
            )
        );
    }

    const int object_count = static_cast<int>(host_objects.size());

    std::vector<aabb> host_bboxes;
    host_bboxes.reserve(host_objects.size());
    for (const shape& object : host_objects) {
        host_bboxes.push_back(shape_bbox(object, mesh_data.vertices.data()));
    }

    std::vector<bvh_node> host_nodes;
    build_bvh(
        host_nodes,
        host_objects,
        host_bboxes,
        mesh_data.vertices.data(),
        0,
        object_count
    );

    float3* device_output = nullptr;
    cudaMalloc(&device_output, image_bytes);
    shape* device_objects = nullptr;
    vertex* device_vertices = nullptr;
    bvh_node* device_nodes = nullptr;
    cudaMalloc(&device_objects,host_objects.size() * sizeof(shape));
    cudaMemcpy(
        device_objects,
        host_objects.data(),
        host_objects.size() * sizeof(shape),
        cudaMemcpyHostToDevice
    );

    cudaMalloc(
        &device_vertices,
        mesh_data.vertices.size() * sizeof(vertex)
    );
    cudaMemcpy(
        device_vertices,
        mesh_data.vertices.data(),
        mesh_data.vertices.size() * sizeof(vertex),
        cudaMemcpyHostToDevice
    );

    cudaMalloc(&device_nodes,host_nodes.size() * sizeof(bvh_node));
    cudaMemcpy(
        device_nodes,
        host_nodes.data(),
        host_nodes.size() * sizeof(bvh_node),
        cudaMemcpyHostToDevice
    );

    unsigned long long* device_bvh_primitive_tests = nullptr;
    unsigned long long* device_brute_primitive_tests = nullptr;

    cudaMalloc(&device_bvh_primitive_tests, sizeof(unsigned long long));
    cudaMalloc(&device_brute_primitive_tests, sizeof(unsigned long long));

    cudaMemset(device_bvh_primitive_tests, 0, sizeof(unsigned long long));
    cudaMemset(device_brute_primitive_tests, 0, sizeof(unsigned long long));

    
    int* device_mismatch_count = nullptr;
    cudaMalloc(&device_mismatch_count, sizeof(int));
    cudaMemset(device_mismatch_count, 0, sizeof(int));

    int* device_stack_overflow_count = nullptr;
    cudaMalloc(&device_stack_overflow_count, sizeof(int));
    cudaMemset(device_stack_overflow_count, 0, sizeof(int));

    constexpr int block_size = 16;
    const dim3 block(block_size, block_size);
    const dim3 grid(
        (width + block_size - 1) / block_size,
        (height + block_size - 1) / block_size
    );

    constexpr int warmup_iterations = 1;
    constexpr int timed_iterations = 2;
    constexpr int benchmark_rounds = 3;

    cudaEvent_t start_event;
    cudaEvent_t stop_event;
    cudaEventCreate(&start_event);
    cudaEventCreate(&stop_event);

    // 先预热两个分支，避免首次启动开销影响测量。
    for (int i = 0; i < warmup_iterations; ++i) {
        benchmark_render<<<grid, block>>>(
            device_output, width, height,
            device_objects, device_vertices, device_nodes, object_count, true
        );
    }
    for (int i = 0; i < warmup_iterations; ++i) {
        benchmark_render<<<grid, block>>>(
            device_output, width, height,
            device_objects, device_vertices, device_nodes, object_count, false
        );
    }
    cudaDeviceSynchronize();

    // 计时 BVH kernel。
    std::vector<float> bvh_times(benchmark_rounds);
    std::vector<float> brute_times(benchmark_rounds);

    for (int round = 0; round < benchmark_rounds; ++round) {
        // 本轮测 BVH：连续运行 timed_iterations 次，再求单次平均时间。
        cudaEventRecord(start_event);
        for (int i = 0; i < timed_iterations; ++i) {
            benchmark_render<<<grid, block>>>(
                device_output, width, height,
                device_objects, device_vertices, device_nodes, object_count, true
            );
        }
        cudaEventRecord(stop_event);
        cudaEventSynchronize(stop_event);

        float total_ms = 0.0f;
        cudaEventElapsedTime(&total_ms, start_event, stop_event);
        bvh_times[round] = total_ms / timed_iterations;

        // 本轮测暴力遍历。
        cudaEventRecord(start_event);
        for (int i = 0; i < timed_iterations; ++i) {
            benchmark_render<<<grid, block>>>(
                device_output, width, height,
                device_objects, device_vertices, device_nodes, object_count, false
            );
        }
        cudaEventRecord(stop_event);
        cudaEventSynchronize(stop_event);

        total_ms = 0.0f;
        cudaEventElapsedTime(&total_ms, start_event, stop_event);
        brute_times[round] = total_ms / timed_iterations;

        std::printf(
            "Round %d: BVH %.4f ms, brute force %.4f ms\n",
            round + 1,
            bvh_times[round],
            brute_times[round]
        );
    }

    // 排序后取中间值，降低个别快慢轮次对结果的影响。
    std::sort(bvh_times.begin(), bvh_times.end());
    std::sort(brute_times.begin(), brute_times.end());

    const float bvh_median_ms = bvh_times[benchmark_rounds / 2];
    const float brute_median_ms = brute_times[benchmark_rounds / 2];

    std::printf("BVH median kernel time: %.4f ms\n", bvh_median_ms);
    std::printf("Brute-force median kernel time: %.4f ms\n", brute_median_ms);
    std::printf("Median kernel speedup: %.2fx\n", brute_median_ms / bvh_median_ms);

    cudaEventDestroy(start_event);
    cudaEventDestroy(stop_event);

    render_triangle<<<grid, block>>>(
        device_output, width, height,device_objects,device_vertices,device_nodes,object_count,device_mismatch_count,
        device_bvh_primitive_tests,
        device_brute_primitive_tests,
        device_stack_overflow_count
    );
    cudaDeviceSynchronize();

    int host_mismatch_count = 0;
    cudaMemcpy(
        &host_mismatch_count,
        device_mismatch_count,
        sizeof(int),
        cudaMemcpyDeviceToHost
    );

    std::printf(
        "BVH / brute-force mismatches: %d\n",
        host_mismatch_count
    );

    int host_stack_overflow_count = 0;
    cudaMemcpy(
        &host_stack_overflow_count,
        device_stack_overflow_count,
        sizeof(int),
        cudaMemcpyDeviceToHost
    );
    std::printf("BVH stack overflows: %d\n", host_stack_overflow_count);

    unsigned long long host_bvh_primitive_tests = 0;
    unsigned long long host_brute_primitive_tests = 0;

    cudaMemcpy(
        &host_bvh_primitive_tests,
        device_bvh_primitive_tests,
        sizeof(unsigned long long),
        cudaMemcpyDeviceToHost
    );

    cudaMemcpy(
        &host_brute_primitive_tests,
        device_brute_primitive_tests,
        sizeof(unsigned long long),
        cudaMemcpyDeviceToHost
    );

    std::printf(
        "BVH primitive tests: %llu\n",
        host_bvh_primitive_tests
    );
    std::printf(
        "Brute-force primitive tests: %llu\n",
        host_brute_primitive_tests
    );

    if (host_brute_primitive_tests > 0) {
        const double reduction =
            100.0 * (
                1.0 -
                static_cast<double>(host_bvh_primitive_tests) /
                host_brute_primitive_tests
            );

        std::printf("Primitive-test reduction: %.2f%%\n", reduction);
    }

    std::vector<float3> host_output(pixel_count);
    cudaMemcpy(
        host_output.data(),
        device_output,
        image_bytes,
        cudaMemcpyDeviceToHost
    );

    FILE* file = std::fopen("triangle_hit.ppm", "w");
    if (file == nullptr) {
        std::fprintf(stderr, "无法创建 triangle_hit.ppm\n");
        cudaFree(device_output);
        return 1;
    }

    std::fprintf(file, "P3\n%d %d\n255\n", width, height);
    for (const float3& color : host_output) {
        const int red   = static_cast<int>(255.99f * color.x);
        const int green = static_cast<int>(255.99f * color.y);
        const int blue  = static_cast<int>(255.99f * color.z);
        std::fprintf(file, "%d %d %d\n", red, green, blue);
    }


    std::fclose(file);
    cudaFree(device_output);
    cudaFree(device_objects);
    cudaFree(device_vertices);
    cudaFree(device_nodes);
    cudaFree(device_mismatch_count);
    cudaFree(device_bvh_primitive_tests);
    cudaFree(device_brute_primitive_tests);
    cudaFree(device_stack_overflow_count);

    std::printf("已生成 triangle_hit.ppm\n");
    return 0;
}
