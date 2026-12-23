#include "../../src/materials/surface.cuh"
#include "../../src/materials/pbr_sampling.cuh"
#include <cmath>
#include <cstdio>

namespace {
constexpr int checks = 12;

// 单线程计算固定输入，避免随机采样误差掩盖材质公式的变化。
__global__ void evaluate_material(float* values) {
    const vec3 n(0, 0, 1);
    const color white(1, 1, 1);
    values[0] = cook_torrance_brdf(n, n, n, white, 0, 1).x;
    values[1] = pbr_mixture_pdf(n, n, n, 0, 1);
    values[2] = cook_torrance_brdf(n, n, n, white, 1, 1).x;
    values[3] = pbr_mixture_pdf(n, n, n, 1, 1);
    values[4] = cook_torrance_brdf(n, n, -n, white, 0, 1).length_squared();
    values[5] = pbr_mixture_pdf(n, n, -n, 1, 1);

    // 同一张 2×2 RGBA 贴图同时作为颜色和数据，检查两种解码路径。
    const unsigned char pixels[] = {
        0, 128, 0, 0, 255, 128, 0, 0,
        0, 128, 0, 0, 255, 128, 0, 0
    };
    material mat;
    mat.type = PBR;
    mat.use_image_texture = true;
    mat.image_pixels = mat.metallic_pixels = pixels;
    mat.image_width = mat.image_height = 2;
    mat.metallic_width = mat.metallic_height = 2;
    mat.roughness = 0.0f;
    hit_record rec{};
    rec.uv = make_float2(0.5f, 0.5f);
    const auto surface = resolve_pbr_surface(mat, rec);
    values[6] = surface.base_color.x;
    values[7] = surface.base_color.y;
    values[8] = surface.metallic;
    values[9] = surface.roughness;
    mat.type = LAMBERTIAN;
    values[10] = sample_base_color(mat, 0.5f, 0.5f).x;
    mat.image_pixels = nullptr;
    values[11] = sample_base_color(mat, 0, 0).x;
}
} // namespace

int main() {
    // 正入射、粗糙度为 1 时，白色非金属的漫反射和镜面项分别为 0.96/π 和 0.01/π。
    const float expected[checks] = {
        0.97f / pi, 0.97f / pi, 0.25f / pi, 0.25f / pi, 0, 0,
        0.5f, 0.2158605f, 0.5f, 0.04f, 1, 1
    };
    float actual[checks]{};
    float* device = nullptr;
    if (cudaMalloc(&device, sizeof(actual)) != cudaSuccess) return 1;
    evaluate_material<<<1, 1>>>(device);
    const bool ok = cudaGetLastError() == cudaSuccess &&
        cudaMemcpy(actual, device, sizeof(actual), cudaMemcpyDeviceToHost) == cudaSuccess;
    if (cudaFree(device) != cudaSuccess || !ok) return 1;
    for (int i = 0; i < checks; ++i) {
        if (!std::isfinite(actual[i]) || std::fabs(actual[i] - expected[i]) > 1e-5f) {
            std::fprintf(stderr, "Material check %d: expected %g, got %g\n",
                         i, expected[i], actual[i]);
            return 1;
        }
    }
    std::printf("Material checks passed: %d\n", checks);
    return 0;
}
