#include "../../src/geometry/triangle.cuh"

#include <cstdio>
#include <vector>

// 每个 CUDA 线程负责一个像素：生成射线、求交并写入颜色。
__global__ void render_triangle(
    float3* output,
    int width,
    int height,
    triangle tri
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

    hit_record rec;
    const bool hit = hit_triangle(
        tri,
        r,
        interval(0.001f, infinity),
        rec
    );

    const float3 color = hit
        ? make_float3(1.0f, 0.0f, 0.0f)  // 命中：红色
        : make_float3(0.0f, 0.0f, 0.0f); // 未命中：黑色

    output[y * width + x] = color;
}

int main() {
    constexpr int width = 256;
    constexpr int height = 256;
    const size_t pixel_count = static_cast<size_t>(width) * height;
    const size_t image_bytes = pixel_count * sizeof(float3);

    // 三个顶点位于 z=-1 平面，材质索引暂时只用于验证数据传递。
    const triangle tri{
        point3(-0.5f, -0.5f, -1.0f),
        point3( 0.5f, -0.5f, -1.0f),
        point3( 0.0f,  0.5f, -1.0f),
        0
    };

    float3* device_output = nullptr;
    cudaMalloc(&device_output, image_bytes);

    constexpr int block_size = 16;
    const dim3 block(block_size, block_size);
    const dim3 grid(
        (width + block_size - 1) / block_size,
        (height + block_size - 1) / block_size
    );

    render_triangle<<<grid, block>>>(
        device_output, width, height, tri
    );
    cudaDeviceSynchronize();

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

    std::printf("已生成 triangle_hit.ppm\n");
    return 0;
}