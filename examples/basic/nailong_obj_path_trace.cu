#include "../../src/gpu/cuda/useful.cuh"
#include "../../src/rendering/path_tracer/camera.cuh"
#include "../../src/geometry/mesh.cuh"
#include "../../src/geometry/hittable_list.cuh"
#include "../../src/acceleration/bvh.cuh"
#include "../../src/loading/obj_mesh_loader.cuh"
#include "../../src/scene/scene_builder.cuh"
#include "../../src/gpu/cuda/device_scene.cuh"

#define STB_IMAGE_IMPLEMENTATION
#include "../../third_party/stb_image.h"

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

// 每个 CUDA 线程渲染一个像素；相机对像素进行多次随机采样并累计路径颜色。
__global__ void render_mesh(
    float3* __restrict__ output,
    camera cam,
    hittable_list world,
    sphere_light area_light,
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
            area_light,
            cam.max_depth,
            &random_state
        );
    }

    // 对样本取平均，再进行 gamma 2.0 校正，映射到 [0,1] 显示范围。
    const float scale = 1.0f / cam.samples_per_pixel;
    const float red = linear_to_srgb(pixel_color.x * scale);
    const float green = linear_to_srgb(pixel_color.y * scale);
    const float blue = linear_to_srgb(pixel_color.z * scale);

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

    // 加载 Nailong OBJ、关联的 MTL 材质和纹理。
    obj_mesh_source imported_obj;
    std::string obj_warning;
    std::string obj_error;

    const std::string obj_directory = "../../assets/models/nailong/";
    const std::string obj_path = obj_directory + "big_nailong.obj";

    const bool obj_loaded = load_obj_source(
        obj_path,
        imported_obj,
        obj_warning,
        obj_error
    );

    if (!obj_warning.empty()) {
        std::fprintf(stderr, "OBJ warning: %s\n", obj_warning.c_str());
    }

    if (!obj_loaded) {
        std::fprintf(stderr, "OBJ load failed: %s\n", obj_error.c_str());
        cudaFree(device_texture_pixels);
        return 1;
    }

    auto& obj_attrib = imported_obj.attrib;
    if (obj_attrib.vertices.size() < 3) {
        std::fprintf(stderr, "OBJ contains no vertex positions.\n");
        cudaFree(device_texture_pixels);
        return 1;
    }

    auto& obj_shapes = imported_obj.shapes;
    auto& obj_materials = imported_obj.materials;

    // 用旋转后的坐标计算包围盒，避免把模型放倒或放到地面以下。
    std::size_t obj_triangle_count = 0;
    for (const tinyobj::shape_t& obj_shape : obj_shapes) {
        obj_triangle_count += obj_shape.mesh.indices.size() / 3;
    }

    std::printf(
        "OBJ loaded: %zu positions, %zu UVs, %zu normals, %zu triangles, %zu materials\n",
        obj_attrib.vertices.size() / 3,
        obj_attrib.texcoords.size() / 2,
        obj_attrib.normals.size() / 3,
        obj_triangle_count,
        obj_materials.size()
    );

    // 将 OBJ 原始数据转换为渲染器使用的 mesh。
    obj_mesh_data converted_obj;
    std::string conversion_error;

    if (!convert_obj_mesh(
            imported_obj,
            1.8f,   // 目标模型高度
            -1.05f, // 地面高度
            34.0f,  // 绕 Y 轴的朝向角
            converted_obj,
            conversion_error
        )) {
        std::fprintf(stderr, "OBJ conversion failed: %s\n",
                    conversion_error.c_str());
        cudaFree(device_texture_pixels);
        return 1;
    }

    // 使用转换结果；材质编号按三角形顺序保存。
    mesh& imported_mesh = converted_obj.geometry;
    std::vector<int>& imported_material_ids =
        converted_obj.triangle_material_ids;

    std::printf(
        "Converted mesh: %zu vertices, %zu triangles\n",
        imported_mesh.vertices.size(),
        imported_mesh.triangle_count()
    );

    const auto start_time = std::chrono::steady_clock::now();

    // 场景主体使用导入的 OBJ 网格；地面继续作为两个三角形追加。
    mesh scene_mesh = imported_mesh;
    const std::size_t imported_triangle_count = scene_mesh.triangle_count();

    // 地面顶点放在 OBJ 顶点之后，避免覆盖 OBJ 的位置、UV 和法线。
    const int floor_vertex_start = static_cast<int>(scene_mesh.vertices.size());
    scene_mesh.vertices.push_back(point3(-8.0f, -1.05f, -8.0f));
    scene_mesh.vertices.push_back(point3( 8.0f, -1.05f, -8.0f));
    scene_mesh.vertices.push_back(point3( 8.0f, -1.05f,  8.0f));
    scene_mesh.vertices.push_back(point3(-8.0f, -1.05f,  8.0f));
    scene_mesh.indices.insert(
        scene_mesh.indices.end(),
        {
            floor_vertex_start, floor_vertex_start + 3, floor_vertex_start + 2,
            floor_vertex_start, floor_vertex_start + 2, floor_vertex_start + 1
        }
    );

    // 给地面设置 UV 和朝上的法线；保留 OBJ 网格已有法线。
    scene_mesh.vertices[floor_vertex_start + 0].uv = make_float2(0.0f, 0.0f);
    scene_mesh.vertices[floor_vertex_start + 1].uv = make_float2(1.0f, 0.0f);
    scene_mesh.vertices[floor_vertex_start + 2].uv = make_float2(1.0f, 1.0f);
    scene_mesh.vertices[floor_vertex_start + 3].uv = make_float2(0.0f, 1.0f);
    for (int i = 0; i < 4; ++i) {
        scene_mesh.vertices[floor_vertex_start + i].normal =
            vec3(0.0f, 1.0f, 0.0f);
    }

    if (!scene_mesh.valid()) {
        std::fprintf(stderr, "Scene mesh indices are invalid.\n");
        cudaFree(device_texture_pixels);
        return 1;
    }

    // 读取并上传 MTL 的 map_Kd 图片；每个 OBJ 材质可拥有独立贴图。
    std::vector<unsigned char*> device_mtl_textures(
        obj_materials.size(), nullptr
    );
    std::vector<int> mtl_texture_widths(obj_materials.size(), 0);
    std::vector<int> mtl_texture_heights(obj_materials.size(), 0);

    std::vector<unsigned char*> device_roughness_textures(
        obj_materials.size(), nullptr
    );
    std::vector<int> roughness_widths(obj_materials.size(), 0);
    std::vector<int> roughness_heights(obj_materials.size(), 0);

    std::vector<unsigned char*> device_metallic_textures(
        obj_materials.size(), nullptr
    );
    std::vector<int> metallic_widths(obj_materials.size(), 0);
    std::vector<int> metallic_heights(obj_materials.size(), 0);

    auto free_mtl_textures = [&]() {
        auto free_texture_array = [](std::vector<unsigned char*>& textures) {
            for (unsigned char* texture : textures) {
                if (texture != nullptr) {
                    cudaFree(texture);
                    texture = nullptr;
                }
            }
        };

        free_texture_array(device_mtl_textures);
        free_texture_array(device_roughness_textures);
        free_texture_array(device_metallic_textures);
    };

        // 将一张图片解码为 RGBA，并上传到指定的 GPU 缓冲区。
    auto load_and_upload_texture =
        [&](const std::string& texture_name,
            unsigned char*& device_pixels,
            int& width,
            int& height,
            const char* texture_type) -> bool {
            if (texture_name.empty()) {
                return true; // 贴图可选；留空表示使用材质标量值。
            }

            const std::string texture_path = obj_directory + texture_name;
            int source_channels = 0;

            unsigned char* host_pixels = stbi_load(
                texture_path.c_str(),
                &width,
                &height,
                &source_channels,
                4
            );

            if (host_pixels == nullptr) {
                std::fprintf(
                    stderr,
                    "Failed to load %s texture %s: %s\n",
                    texture_type,
                    texture_path.c_str(),
                    stbi_failure_reason()
                );
                return false;
            }

            const std::size_t texture_bytes =
                static_cast<std::size_t>(width) * height * 4;

            cudaError_t result =
                cudaMalloc(reinterpret_cast<void**>(&device_pixels), texture_bytes);

            if (result == cudaSuccess) {
                result = cudaMemcpy(
                    device_pixels,
                    host_pixels,
                    texture_bytes,
                    cudaMemcpyHostToDevice
                );
            }

            const std::size_t pixel_count =
            static_cast<std::size_t>(width) * height;

            unsigned int min_value = 255;
            unsigned int max_value = 0;
            double sum = 0.0;

            for (std::size_t pixel = 0; pixel < pixel_count; ++pixel) {
                // stbi_load 强制读成 RGBA；每个像素占 4 字节，
                // pixel * 4 指向这个像素的 R 通道。
                const unsigned int value = host_pixels[pixel * 4];

                if (value < min_value) min_value = value;
                if (value > max_value) max_value = value;
                sum += value;
            }

            std::printf(
                "%s R channel: min=%u, max=%u, average=%.1f\\n",
                texture_type,
                min_value,
                max_value,
                sum / pixel_count
            );

            stbi_image_free(host_pixels);

            if (result != cudaSuccess) {
                std::fprintf(
                    stderr,
                    "Failed to upload %s texture %s: %s\n",
                    texture_type,
                    texture_path.c_str(),
                    cudaGetErrorString(result)
                );

                if (device_pixels != nullptr) {
                    cudaFree(device_pixels);
                    device_pixels = nullptr;
                }
                return false;
            }

            std::printf(
                "Loaded %s texture: %s (%d x %d)\n",
                texture_type,
                texture_path.c_str(),
                width,
                height
            );
            return true;
        };

    for (std::size_t i = 0; i < obj_materials.size(); ++i) {
        if (!load_and_upload_texture(
                obj_materials[i].diffuse_texname,
                device_mtl_textures[i],
                mtl_texture_widths[i],
                mtl_texture_heights[i],
                "Base Color")) {
            free_mtl_textures();
            cudaFree(device_texture_pixels);
            return 1;
        }
    }

        for (std::size_t i = 0; i < obj_materials.size(); ++i) {
        const tinyobj::material_t& obj_material = obj_materials[i];

        // 兼容现代 MTL 名称，并回退到模型当前使用的旧式字段。
        const std::string& roughness_name =
            !obj_material.roughness_texname.empty()
                ? obj_material.roughness_texname
                : obj_material.specular_highlight_texname;

        std::string metallic_name =
            !obj_material.metallic_texname.empty()
                ? obj_material.metallic_texname
                : obj_material.reflection_texname;

        // tinyobjloader recognizes `refl`, while this MTL uses Blender's
        // `map_refl`; unsupported keys are preserved in unknown_parameter.
        if (metallic_name.empty()) {
            const auto legacy_metallic =
                obj_material.unknown_parameter.find("map_refl");
            if (legacy_metallic != obj_material.unknown_parameter.end()) {
                metallic_name = legacy_metallic->second;
            }
        }

        if (!load_and_upload_texture(
                roughness_name,
                device_roughness_textures[i],
                roughness_widths[i],
                roughness_heights[i],
                "Roughness") ||
            !load_and_upload_texture(
                metallic_name,
                device_metallic_textures[i],
                metallic_widths[i],
                metallic_heights[i],
                "Metallic")) {
            free_mtl_textures();
            cudaFree(device_texture_pixels);
            return 1;
        }
    }

    // 不同物体使用不同材质；OBJ 网格和地面分别使用材质 0、1。
    scene_builder scene;

    // 给后面的 BVH 和 GPU 上传代码保留原有变量名；
    // 它们现在引用构建器内部的数组。
    std::vector<material>& host_materials = scene.materials;
    std::vector<shape>& host_shapes = scene.shapes;

    // 注册场景固定材质，返回值就是写入 shape 的材质编号。
    const int obj_default_material =
        scene.add_material(make_lambertian(color(0.75f, 0.32f, 0.16f)));

    const int floor_material = scene.add_material(
        make_image_lambertian(
            device_texture_pixels,
            texture_width,
            texture_height
        )
    );

    // 按原有顺序追加 OBJ/MTL 材质，这样 OBJ 的材质编号仍能映射到正确位置。
    const int imported_material_base =
        static_cast<int>(host_materials.size());

    for (std::size_t i = 0; i < obj_materials.size(); ++i) {
        const tinyobj::material_t& obj_material = obj_materials[i];
        const color diffuse_color(
            obj_material.diffuse[0],
            obj_material.diffuse[1],
            obj_material.diffuse[2]
        );

        // 每个 OBJ 材质都使用 PBR 散射；Base Color 贴图是可选的。
        material imported_material = make_pbr_material(diffuse_color);
        if (device_mtl_textures[i] != nullptr) {
            imported_material.use_image_texture = true;
            imported_material.image_pixels = device_mtl_textures[i];
            imported_material.image_width = mtl_texture_widths[i];
            imported_material.image_height = mtl_texture_heights[i];
        }

        // 将 MTL 标量参数限制在物理有效范围 [0, 1]。
        imported_material.metallic = fminf(
            fmaxf(static_cast<float>(obj_material.metallic), 0.0f),
            1.0f
        );

        const float mtl_roughness =
            obj_material.roughness > 0.0f
                ? static_cast<float>(obj_material.roughness)
                : 0.6f;  // 当前模型只提供粗糙度贴图，标量值缺省时先用中间值

        imported_material.roughness = fminf(
            fmaxf(mtl_roughness, 0.0f),
            1.0f
        );

        imported_material.roughness_pixels =
            device_roughness_textures[i];
        imported_material.roughness_width =
            roughness_widths[i];
        imported_material.roughness_height =
            roughness_heights[i];

        imported_material.metallic_pixels = 
            device_metallic_textures[i];
        imported_material.metallic_width =
            metallic_widths[i];
        imported_material.metallic_height =
            metallic_heights[i];

        scene.add_material(imported_material);
    }

    // 先为网格的每个三角形算出场景材质编号
    std::vector<int> triangle_material_indices(
        scene_mesh.triangle_count(),
        floor_material
    );

    // OBJ 三角形使用 MTL 指定的材质；未指定或编号无效时用默认材质。
    for (std::size_t triangle_index = 0;
        triangle_index < imported_triangle_count;
        ++triangle_index) {
        const int obj_material_id = imported_material_ids[triangle_index];

        if (obj_material_id >= 0 &&
            obj_material_id < static_cast<int>(obj_materials.size())) {
            triangle_material_indices[triangle_index] =
                imported_material_base + obj_material_id;
        } else {
            triangle_material_indices[triangle_index] =
                obj_default_material;
        }
    }

    if (!scene.add_mesh(scene_mesh, triangle_material_indices)) {
        std::fprintf(stderr, "创建mesh到屏幕失败.\n");
        free_mtl_textures();
        cudaFree(device_texture_pixels);
        return 1;
    }

    // 球体创建时传入对应材质编号，构建器负责写入 shape。
    scene.add_sphere(
        point3(-2.25f, -0.60f, 0.0f),
        0.45f,
        make_metal(color(0.72f, 0.82f, 0.95f), 0.04f)
    );

    scene.add_sphere(
        point3(2.10f, -0.72f, 0.2f),
        0.33f,
        make_dielectric(1.5f)
    );

    scene.add_sphere(
        point3(0.0f, -0.68f, 2.0f),
        0.37f,
        make_lambertian(color(0.22f, 0.65f, 0.30f))
    );

    // 放在模型上方的测试光源。
    const sphere_light area_light(
        point3(0.0f, 3.0f, 0.0f),
        0.6f,
        color(4.0f, 4.0f, 4.0f)
    );

    scene.add_sphere(
        area_light.center,
        area_light.radius,
        make_emissive_lambertian(
            color(0.0f, 0.0f, 0.0f),
            area_light.emission
        )
    );

    // CPU 端从索引和顶点位置计算每个三角形的 AABB，再构建 BVH。
    if(!scene.build_acceleration(scene_mesh.vertices.data())){
        std::fprintf(stderr,"构建BVH失败\n");
        free_mtl_textures();
        cudaFree(device_texture_pixels);
        return 1;
    }

    std::vector<bvh_node>& host_bvh = scene.bvh_nodes;

    // 上传索引图元、共享顶点、BVH 和材质到 GPU。
    device_scene gpu_scene;
    std::string upload_error;
    if(!gpu_scene.upload(scene,scene_mesh,upload_error)){
        std::fprintf(stderr,"GPU scene上传失败: %s\n",upload_error.c_str());
        free_mtl_textures();
        cudaFree(device_texture_pixels);
        return 1;
    }
    hittable_list world = gpu_scene.view;

    // 提高分辨率和每像素随机采样数，降低轮廓边缘的锯齿与采样噪声。
    camera cam;
    cam.aspect_ratio = 16.0f / 9.0f;
    cam.image_width = 1920;
    cam.samples_per_pixel = 64;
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

    render_mesh<<<grid, block>>>(
        device_output,
        cam,
        world,
        area_light,
        2026ULL
    );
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

    FILE* image_file = std::fopen("./results/nailong_obj_path_trace.ppm", "w");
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
    cudaFree(device_texture_pixels);
    free_mtl_textures();

    const auto end_time = std::chrono::steady_clock::now();
    const double total_seconds =
        std::chrono::duration<double>(end_time - start_time).count();
    std::printf(
        "Rendered %zu mesh triangles (%zu total shapes) at %d x %d, %d spp, depth %d.\n",
        scene_mesh.triangle_count(),
        host_shapes.size(),
        width,
        height,
        cam.samples_per_pixel,
        cam.max_depth
    );
    std::printf("Wrote ./results/nailong_obj_path_trace.ppm\n");
    std::printf("Total program time: %.3f s\n", total_seconds);
    return 0;
}
