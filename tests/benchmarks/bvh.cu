#include "../common/triangle_grid.cuh"
#include "../../src/acceleration/bvh_traversal.cuh"
#include "../../src/gpu/cuda/cuda_timer.cuh"
#include <algorithm>
#include <array>
#include <cmath>

namespace {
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
} // namespace

bool benchmark_bvh(
    const hittable_list& world, device_framebuffer& frame,
    dim3 grid, dim3 block
){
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
