#include "../../src/gpu/cuda/useful.cuh"
#include "../../src/rendering/path_tracer/camera.cuh"
#include "../../src/geometry/mesh.cuh"
#include "../../src/geometry/hittable_list.cuh"
#include "../../src/acceleration/bvh.cuh"

#define STB_IMAGE_IMPLEMENTATION
#include "../../third_party/stb_image.h"

#include <chrono>
#include <cstdio>
#include <vector>

// 每个 CUDA 线程渲染一个像素；相机对像素进行多次随机采样并累计路径颜色。
__global__ void render_mesh(
    float3* __restrict__ output,
    camera cam,
    hittable_list world,
    unsigned long long seed
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= cam.image_width || y >= cam.image_height) {
        return;
    }

    const int pixel_index = y * cam.image_width + x;
    curandState random_state;
    curand_init(seed, pixel_index, 0, &random_state);

    color pixel_color(0.0f, 0.0f, 0.0f);
    for (int sample = 0; sample < cam.samples_per_pixel; ++sample) {
        const ray camera_ray = cam.get_ray(x, y, &random_state);
        pixel_color += cam.ray_color(
            camera_ray,
            world,
            cam.max_depth,
            &random_state
        );
    }

    // 对样本取平均，再进行 gamma 2.0 校正，映射到 [0,1] 显示范围。
    const float scale = 1.0f / cam.samples_per_pixel;
    const float red = sqrtf(fmaxf(0.0f, pixel_color.x * scale));
    const float green = sqrtf(fmaxf(0.0f, pixel_color.y * scale));
    const float blue = sqrtf(fmaxf(0.0f, pixel_color.z * scale));

    output[pixel_index] = make_float3(
        fminf(red, 0.999f),
        fminf(green, 0.999f),
        fminf(blue, 0.999f)
    );
}

int main() {
    // 加载图片
    int texture_width = 0;
    int texture_height = 0;
    int source_channels = 0;

    unsigned char* test_pixels = stbi_load(
        "../../assets/textures/nailoong.png",
        &texture_width,
        &texture_height,
        &source_channels,
        4 //请求解码为RGBA 四通道
    );

    if(test_pixels == nullptr){
        std::fprintf(
            stderr,
            "加载图片失败: %s \n",
            stbi_failure_reason()
        );
        return 1;
    }

    std::printf(
        "成功加载图片: %d x %d, 通道数: %d \n",
        texture_width,
        texture_height,
        source_channels
    );

    const std::size_t texture_bytes =
    static_cast<std::size_t>(texture_width) * texture_height * 4;

    unsigned char* device_texture_pixels = nullptr;

    cudaError_t texture_error =
        cudaMalloc(&device_texture_pixels, texture_bytes);

    if (texture_error != cudaSuccess) {
        std::fprintf(stderr, "Texture cudaMalloc failed: %s\n",
                    cudaGetErrorString(texture_error));
        stbi_image_free(test_pixels);
        return 1;
    }

    texture_error = cudaMemcpy(
        device_texture_pixels,
        test_pixels,
        texture_bytes,
        cudaMemcpyHostToDevice
    );

    if (texture_error != cudaSuccess) {
        std::fprintf(stderr, "Texture cudaMemcpy failed: %s\n",
                    cudaGetErrorString(texture_error));
        cudaFree(device_texture_pixels);
        stbi_image_free(test_pixels);
        return 1;
    }

    stbi_image_free(test_pixels);

    const auto start_time = std::chrono::steady_clock::now();

    // 立方体 Mesh 使用 8 个共享顶点；每个面由两个三角形组成。
    mesh cube_mesh;
    // 每个面独立使用 4 个顶点，避免法线跨立方体棱边平均。
    // 六个面的顶点顺序均朝向面外。
    cube_mesh.vertices = {
        // z+ 面：0–3
        point3(-1.0f, -1.0f,  1.0f),
        point3( 1.0f, -1.0f,  1.0f),
        point3( 1.0f,  1.0f,  1.0f),
        point3(-1.0f,  1.0f,  1.0f),

        // z- 面：4–7
        point3(-1.0f, -1.0f, -1.0f),
        point3( 1.0f,  1.0f, -1.0f),
        point3( 1.0f, -1.0f, -1.0f),
        point3(-1.0f,  1.0f, -1.0f),

        // x+ 面：8–11
        point3( 1.0f, -1.0f, -1.0f),
        point3( 1.0f,  1.0f, -1.0f),
        point3( 1.0f,  1.0f,  1.0f),
        point3( 1.0f, -1.0f,  1.0f),

        // x- 面：12–15
        point3(-1.0f, -1.0f, -1.0f),
        point3(-1.0f, -1.0f,  1.0f),
        point3(-1.0f,  1.0f,  1.0f),
        point3(-1.0f,  1.0f, -1.0f),

        // y+ 面：16–19
        point3(-1.0f,  1.0f, -1.0f),
        point3(-1.0f,  1.0f,  1.0f),
        point3( 1.0f,  1.0f,  1.0f),
        point3( 1.0f,  1.0f, -1.0f),

        // y- 面：20–23
        point3(-1.0f, -1.0f, -1.0f),
        point3( 1.0f, -1.0f, -1.0f),
        point3( 1.0f, -1.0f,  1.0f),
        point3(-1.0f, -1.0f,  1.0f)
    };

    // 每个面由两个三角形组成，索引只在该面的 4 个顶点内共享。
    cube_mesh.indices = {
        0,  1,  2,   0,  2,  3,  // z+
        4,  5,  6,   4,  7,  5,  // z-
        8,  9, 10,   8, 10, 11,  // x+
        12, 13, 14,  12, 14, 15,  // x-
        16, 17, 18,  16, 18, 19,  // y+
        20, 21, 22,  20, 22, 23   // y-
    };

    // 添加一个由两个三角形组成的大地面，绕序使法线朝上（+Y）。
    const int floor_vertex_start = static_cast<int>(cube_mesh.vertices.size());
    cube_mesh.vertices.push_back(point3(-8.0f, -1.05f, -8.0f));
    cube_mesh.vertices.push_back(point3( 8.0f, -1.05f, -8.0f));
    cube_mesh.vertices.push_back(point3( 8.0f, -1.05f,  8.0f));
    cube_mesh.vertices.push_back(point3(-8.0f, -1.05f,  8.0f));
    cube_mesh.indices.insert(
        cube_mesh.indices.end(),
        {
            floor_vertex_start, floor_vertex_start + 3, floor_vertex_start + 2,
            floor_vertex_start, floor_vertex_start + 2, floor_vertex_start + 1
        }
    );

    // 立方体每个面使用 4 个独立顶点，按面设置 0–1 的 UV。
    for (int face = 0; face < 6; ++face) {
        const int base = face * 4;

        if (face == 1) {
            cube_mesh.vertices[base + 0].uv = make_float2(0.0f, 0.0f);
            cube_mesh.vertices[base + 1].uv = make_float2(1.0f, 1.0f);
            cube_mesh.vertices[base + 2].uv = make_float2(1.0f, 0.0f);
            cube_mesh.vertices[base + 3].uv = make_float2(0.0f, 1.0f);
        } else {
            cube_mesh.vertices[base + 0].uv = make_float2(0.0f, 0.0f);
            cube_mesh.vertices[base + 1].uv = make_float2(1.0f, 0.0f);
            cube_mesh.vertices[base + 2].uv = make_float2(1.0f, 1.0f);
            cube_mesh.vertices[base + 3].uv = make_float2(0.0f, 1.0f);
        }
    }

    // 地面四个顶点也映射到完整的 0–1 区域。
    cube_mesh.vertices[floor_vertex_start + 0].uv = make_float2(0.0f, 0.0f);
    cube_mesh.vertices[floor_vertex_start + 1].uv = make_float2(1.0f, 0.0f);
    cube_mesh.vertices[floor_vertex_start + 2].uv = make_float2(1.0f, 1.0f);
    cube_mesh.vertices[floor_vertex_start + 3].uv = make_float2(0.0f, 1.0f);

    if (!cube_mesh.valid()) {
        std::fprintf(stderr, "Cube mesh indices are invalid.\n");
        return 1;
    }
    cube_mesh.compute_vertex_normals();

    // 不同物体使用不同材质；三角形面按立方体/地面分配材质。
    std::vector<material> host_materials;
    host_materials.push_back(make_lambertian(color(0.75f, 0.32f, 0.16f))); // 立方体
    // host_materials.push_back(
    //     make_uv_checker_lambertian(
    //         color(0.88f, 0.88f, 0.88f),
    //         color(0.12f, 0.12f, 0.12f),
    //         8.0f
    //     )
    // ); // 地面棋盘格
    host_materials.push_back(
        make_image_lambertian(
            device_texture_pixels,
            texture_width,
            texture_height
        )
    ); // 地面图片纹理
    host_materials.push_back(make_metal(color(0.72f, 0.82f, 0.95f), 0.04f)); // 金属球
    host_materials.push_back(make_dielectric(1.5f)); // 玻璃球
    host_materials.push_back(make_lambertian(color(0.22f, 0.65f, 0.30f))); // 绿色球

    // 每个 BVH 三角形图元只保存三个索引和材质编号，不复制顶点坐标。
    std::vector<shape> host_shapes;
    host_shapes.reserve(cube_mesh.triangle_count());
    for (std::size_t triangle_index = 0;
         triangle_index < cube_mesh.triangle_count();
         ++triangle_index) {
        const std::size_t index_offset = triangle_index * 3;
        const int material_index = (triangle_index < 12) ? 0 : 1;
        host_shapes.push_back(make_triangle(
            cube_mesh.indices[index_offset],
            cube_mesh.indices[index_offset + 1],
            cube_mesh.indices[index_offset + 2],
            material_index
        ));
    }

    // 添加金属、玻璃和漫反射球体，展示不同材质的散射效果。
    host_shapes.push_back(make_sphere(point3(-2.25f, -0.60f, 0.0f), 0.45f, 2));
    host_shapes.push_back(make_sphere(point3( 2.10f, -0.72f, 0.2f), 0.33f, 3));
    host_shapes.push_back(make_sphere(point3( 0.0f, -0.68f, 2.0f), 0.37f, 4));

    // CPU 端从索引和顶点位置计算每个三角形的 AABB，再构建 BVH。
    std::vector<aabb> host_bboxes;
    host_bboxes.reserve(host_shapes.size());
    for (const shape& object : host_shapes) {
        host_bboxes.push_back(
            shape_bbox(object, cube_mesh.vertices.data())
        );
    }

    std::vector<bvh_node> host_bvh;
    host_bvh.reserve(host_shapes.size() * 2);
    build_bvh(
        host_bvh,
        host_shapes,
        host_bboxes,
        cube_mesh.vertices.data(),
        0,
        static_cast<int>(host_shapes.size())
    );

    // 上传索引图元、共享顶点、BVH 和材质到 GPU。
    shape* device_shapes = nullptr;
    vertex* device_vertices = nullptr;
    bvh_node* device_bvh = nullptr;
    material* device_materials = nullptr;

    cudaMalloc(&device_shapes, host_shapes.size() * sizeof(shape));
    cudaMemcpy(
        device_shapes,
        host_shapes.data(),
        host_shapes.size() * sizeof(shape),
        cudaMemcpyHostToDevice
    );

    cudaMalloc(
        &device_vertices,
        cube_mesh.vertices.size() * sizeof(vertex)
    );
    cudaMemcpy(
        device_vertices,
        cube_mesh.vertices.data(),
        cube_mesh.vertices.size() * sizeof(vertex),
        cudaMemcpyHostToDevice
    );

    cudaMalloc(&device_bvh, host_bvh.size() * sizeof(bvh_node));
    cudaMemcpy(
        device_bvh,
        host_bvh.data(),
        host_bvh.size() * sizeof(bvh_node),
        cudaMemcpyHostToDevice
    );

    cudaMalloc(&device_materials, host_materials.size() * sizeof(material));
    cudaMemcpy(
        device_materials,
        host_materials.data(),
        host_materials.size() * sizeof(material),
        cudaMemcpyHostToDevice
    );

    hittable_list world;
    world.objects = device_shapes;
    world.vertices = device_vertices;
    world.materials = device_materials;
    world.count = static_cast<int>(host_shapes.size());
    world.material_count = static_cast<int>(host_materials.size());
    world.bvh_nodes = device_bvh;
    world.bvh_count = static_cast<int>(host_bvh.size());

    // 提高分辨率和每像素随机采样数，降低轮廓边缘的锯齿与采样噪声。
    camera cam;
    cam.aspect_ratio = 16.0f / 9.0f;
    cam.image_width = 1960;
    cam.samples_per_pixel = 96;
    cam.max_depth = 16;
    cam.vfov = 38.0f;
    cam.lookfrom = point3(4.0f, 3.0f, 6.0f);
    cam.lookat = point3(0.0f, -0.25f, 0.0f);
    cam.vup = point3(0.0f, 1.0f, 0.0f);
    cam.defocus_angle = 0.0f;
    cam.focus_dist = 7.5f;
    cam.initialize();

    const int width = cam.image_width;
    const int height = cam.image_height;
    const std::size_t image_bytes =
        static_cast<std::size_t>(width) * height * sizeof(float3);
    float3* device_output = nullptr;
    cudaMalloc(&device_output, image_bytes);

    constexpr int block_size = 16;
    const dim3 block(block_size, block_size);
    const dim3 grid(
        (width + block_size - 1) / block_size,
        (height + block_size - 1) / block_size
    );

    render_mesh<<<grid, block>>>(device_output, cam, world, 2026ULL);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA launch error: %s\n", cudaGetErrorString(error));
        return 1;
    }
    error = cudaDeviceSynchronize();
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA execution error: %s\n", cudaGetErrorString(error));
        return 1;
    }

    std::vector<float3> host_output(static_cast<std::size_t>(width) * height);
    cudaMemcpy(
        host_output.data(),
        device_output,
        image_bytes,
        cudaMemcpyDeviceToHost
    );

    FILE* image_file = std::fopen("./results/triangle_mesh_path_trace.ppm", "w");
    if (image_file == nullptr) {
        std::fprintf(stderr, "Could not open output PPM file.\n");
        return 1;
    }

    std::fprintf(image_file, "P3\n%d %d\n255\n", width, height);
    for (const float3& pixel : host_output) {
        const int red = static_cast<int>(255.99f * pixel.x);
        const int green = static_cast<int>(255.99f * pixel.y);
        const int blue = static_cast<int>(255.99f * pixel.z);
        std::fprintf(image_file, "%d %d %d\n", red, green, blue);
    }
    std::fclose(image_file);

    cudaFree(device_output);
    cudaFree(device_shapes);
    cudaFree(device_vertices);
    cudaFree(device_bvh);
    cudaFree(device_materials);
    cudaFree(device_texture_pixels);

    const auto end_time = std::chrono::steady_clock::now();
    const double total_seconds =
        std::chrono::duration<double>(end_time - start_time).count();
    std::printf(
        "Rendered %d triangles at %d x %d, %d spp, depth %d.\n",
        world.count,
        width,
        height,
        cam.samples_per_pixel,
        cam.max_depth
    );
    std::printf("Wrote ./results/triangle_mesh_path_trace.ppm\n");
    std::printf("Total program time: %.3f s\n", total_seconds);
    return 0;
}
