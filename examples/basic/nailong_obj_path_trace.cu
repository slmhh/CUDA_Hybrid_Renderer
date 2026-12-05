#include "../../src/gpu/cuda/useful.cuh"
#include "../../src/rendering/path_tracer/camera.cuh"
#include "../../src/geometry/mesh.cuh"
#include "../../src/geometry/hittable_list.cuh"
#include "../../src/loading/obj_mesh_loader.cuh"
#include "../../src/scene/scene_builder.cuh"
#include "../../src/gpu/cuda/device_scene.cuh"
#include "../../src/rendering/image_writer.cuh"
#include "../../src/rendering/path_tracer/renderer.cuh"

#define STB_IMAGE_IMPLEMENTATION
#include "../../src/loading/texture_loader.cuh"
#include "../../src/loading/obj_material_loader.cuh"

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

int main() {
    // 加载图片
    int texture_width = 0;
    int texture_height = 0;
    int source_channels = 0;
    unsigned char* device_texture_pixels = nullptr;
    texture_channel_stats test_texture_stats;
    std::string texture_error;

    if(!load_and_upload_rgba_texture(
            "../../assets/textures/nailoong.png",
            device_texture_pixels,
            texture_width,
            texture_height,
            source_channels,
            test_texture_stats,
            texture_error
        )) {
        std::fprintf(stderr, "加载图片失败: %s\n", texture_error.c_str());
        return 1;
    }

    std::printf(
        "成功加载图片: %d x %d, 通道数: %d\n",
        texture_width,
        texture_height,
        source_channels
    );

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

    obj_material_texture_set mtl_textures(obj_materials.size());

    // 将一张 MTL 贴图解码为 RGBA 并上传；纹理资源对象负责保存指针和尺寸。
    std::string texture_load_error;

    if (!load_obj_material_textures(
            obj_materials,
            obj_directory,
            mtl_textures,
            texture_load_error
        )) {
        std::fprintf(
            stderr,
            "OBJ material texture loading failed: %s\n",
            texture_load_error.c_str()
        );
        cudaFree(device_texture_pixels);
        return 1;
    }

    // 不同物体使用不同材质；OBJ 网格和地面分别使用材质 0、1。
    scene_builder scene;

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

    // OBJ 中的 material_id 会通过这个偏移转换成场景材质编号。
    const int imported_material_base =
        static_cast<int>(scene.materials.size());

    std::vector<material> converted_obj_materials;
    std::string material_error;

    if (!convert_obj_materials(
            obj_materials,
            mtl_textures,
            converted_obj_materials,
            material_error
        )) {
        std::fprintf(stderr, "OBJ material conversion failed: %s\n",material_error.c_str());
        cudaFree(device_texture_pixels);
        return 1;
    }

    for (const material& imported_material : converted_obj_materials) {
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
        cudaFree(device_texture_pixels);
        return 1;
    }

    // 上传索引图元、共享顶点、BVH 和材质到 GPU。
    device_scene gpu_scene;
    std::string upload_error;
    if(!gpu_scene.upload(scene,scene_mesh,upload_error)){
        std::fprintf(stderr,"GPU scene上传失败: %s\n",upload_error.c_str());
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
    
    std::vector<float3> host_output;
    std::string render_error;

    if (!render_path_trace(
            cam,
            world,
            area_light,
            2026ULL,
            host_output,
            render_error
        )) {
        std::fprintf(stderr, "Rendering failed: %s\n", render_error.c_str());
        cudaFree(device_texture_pixels);
        return 1;
    }

    const std::string output_path = "./results/nailong_obj_path_trace.ppm";

    if (!write_ppm(output_path, host_output, width, height)) {
        std::fprintf(stderr, "Could not write PPM file: %s\n",output_path.c_str());
        cudaFree(device_texture_pixels);
        return 1;
    }

    cudaFree(device_texture_pixels);

    const auto end_time = std::chrono::steady_clock::now();
    const double total_seconds = std::chrono::duration<double>(end_time - start_time).count();
    std::printf(
        "Rendered %zu mesh triangles (%zu total shapes) at %d x %d, %d spp, depth %d.\n",
        scene_mesh.triangle_count(),
        scene.shapes.size(),
        cam.image_width,
        cam.image_height,
        cam.samples_per_pixel,
        cam.max_depth
    );
    std::printf("Wrote ./results/nailong_obj_path_trace.ppm\n");
    std::printf("Total program time: %.3f s\n", total_seconds);
    return 0;
}
