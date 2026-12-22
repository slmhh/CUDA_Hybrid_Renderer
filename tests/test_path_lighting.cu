#include "../src/materials/scatter.cuh"
#include "../src/rendering/path_tracer/camera.cuh"
#include "../src/gpu/cuda/device_scene.cuh"
#include "../src/gpu/cuda/device_framebuffer.cuh"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

constexpr int threads = 65536;
constexpr int samples = 128;

// 只看原点处一块白色粗糙金属。相机沿 -Z 观察，黑壳隔绝天空。
// x、y、z 分别保存仅光源采样、仅 BSDF 采样、两者 MIS 的线性红通道。
__global__ void integrate(camera cam, hittable_list world, sphere_light light,
                          float3* output, int count, int seed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= threads) return;
    curandState rng;
    curand_init(seed, i, 0, &rng);
    const ray eye(point3(0, 0, 0.05f), vec3(0, 0, -1));

    // 半径 0 关闭显式光源采样，场景中仍保留可命中的发光球。
    const sphere_light disabled;
    float3 sum = make_float3(0, 0, 0);
    for (int s = 0; s < count; ++s) {
        sum.x += cam.ray_color(eye, world, light,    1, &rng).x;
        sum.y += cam.ray_color(eye, world, disabled, 2, &rng).x;
        sum.z += cam.ray_color(eye, world, light,    2, &rng).x;
    }
    output[i] = sum;
}

// 着色法线倾斜时，反射样本必须留在真实表面上方。拒绝样本计为零贡献。
__global__ void check_reflection(material mat, float3* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= threads) return;
    curandState rng;
    curand_init(415ULL, i, 0, &rng);
    hit_record rec{};
    rec.geometric_normal = vec3(0, 0, 1);
    rec.normal = unit_vector(vec3(1, 0, 0.2f));
    rec.front_face = true;
    const ray incoming(point3(0, 0, 1), vec3(0, 0, -1));
    ray outgoing;
    color attenuation;
    float pdf;
    surface_parameters surface;
    if (mat.type == PBR) surface = resolve_pbr_surface(mat, rec);
    const bool accepted = scatter(mat, surface, incoming, rec, attenuation, outgoing, pdf, &rng);
    const bool wrong_side = accepted && !(dot(rec.geometric_normal, outgoing.direction) > 0);
    output[i] = make_float3(accepted, wrong_side, 0);
}

// 既检查启动，也检查实际执行和下载。复用一块临时 framebuffer。
bool read_results(const device_framebuffer& frame, std::vector<float3>& host) {
    cudaError_t error = cudaGetLastError();
    if (error == cudaSuccess) error = cudaDeviceSynchronize();
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(error));
        return false;
    }
    std::string message;
    if (!frame.download(host, message)) {
        std::fprintf(stderr, "%s\n", message.c_str());
        return false;
    }
    return true;
}

bool test_direct(bool blocked, device_framebuffer& frame, int seed) {
    mesh surface;
    surface.vertices = {
        vertex(point3(-4, -4, 0)), vertex(point3(4, -4, 0)), vertex(point3(0, 4, 0))
    };
    surface.indices = {0, 1, 2};
    surface.compute_vertex_normals();

    material white = make_pbr_material(color(1, 1, 1));
    white.metallic = 1.0f;
    white.roughness = 1.0f;
    const sphere_light light(point3(0, 0, 5), 4.0f, color(8, 8, 8));
    const material black = make_lambertian(color(0, 0, 0));
    scene_builder scene;
    if (!scene.add_mesh(surface, {scene.add_material(white)})) return false;
    scene.add_sphere(light.center, light.radius,
                     make_emissive_lambertian(color(0, 0, 0), light.emission));
    scene.add_sphere(point3(0, 0, 0), 16.0f, black);
    // 遮挡球覆盖光源的整个立体角，且不挡住相机到原点的射线。
    if (blocked) scene.add_sphere(point3(0, 0, 0.5f), 0.41f, black);

    device_scene gpu;
    std::string message;
    if (!scene.build_acceleration() ||
        !gpu.upload(scene, message)) {
        std::fprintf(stderr, "Test scene failed: %s\n", message.c_str());
        return false;
    }

    camera cam;
    cam.initialize();
    const int count = blocked ? 4 : samples;
    integrate<<<threads / 128, 128>>>(cam, gpu.view, light, frame.data(), count, seed);
    std::vector<float3> data;
    if (!read_results(frame, data)) return false;

    // V=N、F=1、粗糙度 1 时，GGX BRDF = 1 / (2*pi*(1+mu))。
    // 球灯半径与距离之比为 4/5，mu 从 0.6 到 1，积分 8*mu/(1+mu)。
    const double reference = blocked ? 0.0 : 8.0 * (0.4 - std::log(2.0 / 1.6));
    // 按线程分配随机数子序列，用各批次均值的波动估计标准误差。
    double sum[3]{}, sum_sq[3]{};
    for (const auto& v : data) {
        const double batch[] = {v.x / count, v.y / count, v.z / count};
        for (int k = 0; k < 3; ++k) {
            sum[k] += batch[k];
            sum_sq[k] += batch[k] * batch[k];
        }
    }
    bool passed = true;
    const char* names[] = {"Light", "BSDF", "MIS"};
    for (int k = 0; k < 3; ++k) {
        const double value = sum[k] / threads;
        const double variance = (sum_sq[k] - sum[k] * value) / (threads - 1);
        const double se = std::sqrt(std::fmax(0.0, variance) / threads);
        const double tolerance = blocked ? 0.0 : 0.015 * reference;
        const bool ok = std::isfinite(value) && std::fabs(value - reference) <= tolerance;
        std::printf("[%s] %s %s  linear=%.6f  expected=%.6f  SE=%.6f\n",
                    ok ? "PASS" : "FAIL", blocked ? "blocked" : "visible", names[k],
                    value, reference, se);
        passed &= ok;
    }
    return passed;
}

} // namespace

int main() {
    device_framebuffer frame;
    std::string error;
    if (!frame.resize(threads, 1, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    bool passed = true;
    // 每个种子都要通过同一误差阈值，避免只对单一次随机序列验收。
    for (int seed = 2026; seed < 2034; ++seed) {
        std::printf("seed=%d\n", seed);
        passed &= test_direct(false, frame, seed);
    }

    passed &= test_direct(true, frame, 2026);

    const color white(1, 1, 1);
    const material surfaces[] = {
        make_pbr_material(white), make_lambertian(white), make_metal(white, 1.0f)
    };
    const char* names[] = {"PBR", "Lambertian", "Metal"};
    for (int k = 0; k < 3; ++k) {
        check_reflection<<<threads / 128, 128>>>(surfaces[k], frame.data());
        std::vector<float3> data;
        if (!read_results(frame, data)) return 1;
        int accepted = 0, wrong = 0;
        for (const auto& v : data) {
            accepted += static_cast<int>(v.x);
            wrong += static_cast<int>(v.y);
        }
        const bool ok = accepted > 0 && wrong == 0;
        std::printf("[%s] %s tilted normal: accepted=%d wrong_side=%d\n",
                    ok ? "PASS" : "FAIL", names[k], accepted, wrong);
        passed &= ok;
    }
    return passed ? 0 : 1;
}
