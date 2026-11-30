#include "../../src/gpu/cuda/useful.cuh"
#include "../../src/rendering/path_tracer/camera.cuh"
#include "../../src/geometry/mesh.cuh"
#include "../../src/geometry/hittable_list.cuh"
#include "../../src/acceleration/bvh.cuh"

#define STB_IMAGE_IMPLEMENTATION
#include "../../third_party/stb_image.h"

#define TINYOBJLOADER_IMPLEMENTATION
#include "../../third_party/tiny_obj_loader.h"

#include <chrono>
#include <cstdio>
#include <string>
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
    tinyobj::attrib_t obj_attrib;
    std::vector<tinyobj::shape_t> obj_shapes;
    std::vector<tinyobj::material_t> obj_materials;
    std::string obj_warning;
    std::string obj_error;

    const std::string obj_directory = "../../assets/models/nailong/";
    const std::string obj_path = obj_directory + "big_nailong.obj";
    const bool obj_loaded = tinyobj::LoadObj(
        &obj_attrib,
        &obj_shapes,
        &obj_materials,
        &obj_warning,
        &obj_error,
        obj_path.c_str(),
        obj_directory.c_str(),
        true // 将 OBJ 中的多边形面三角化
    );

    if (!obj_warning.empty()) {
        std::fprintf(stderr, "OBJ warning: %s\n", obj_warning.c_str());
    }

    if (!obj_loaded) {
        std::fprintf(stderr, "OBJ load failed: %s\n", obj_error.c_str());
        cudaFree(device_texture_pixels);
        return 1;
    }

    if (obj_attrib.vertices.size() < 3) {
        std::fprintf(stderr, "OBJ contains no vertex positions.\n");
        cudaFree(device_texture_pixels);
        return 1;
    }

    // 该模型按 Z-up 处理：先绕 X 轴 -90° 转为 Y-up，再绕 Y 轴朝向摄像机。
    const float up_axis_rotation = degrees_to_radians(-90.0f);
    const float up_cos = cosf(up_axis_rotation);
    const float up_sin = sinf(up_axis_rotation);
    const float model_yaw = degrees_to_radians(34.0f);
    const float yaw_cos = cosf(model_yaw);
    const float yaw_sin = sinf(model_yaw);

    // 点和方向使用同一组旋转；方向变换不包含平移。
    auto orient_position = [up_cos, up_sin, yaw_cos, yaw_sin](const point3& p) {
        const float x_after_x = p.x;
        const float y_after_x = up_cos * p.y - up_sin * p.z;
        const float z_after_x = up_sin * p.y + up_cos * p.z;
        return point3(
            yaw_cos * x_after_x + yaw_sin * z_after_x,
            y_after_x,
            -yaw_sin * x_after_x + yaw_cos * z_after_x
        );
    };
    auto orient_direction = [up_cos, up_sin, yaw_cos, yaw_sin](const vec3& v) {
        const float x_after_x = v.x;
        const float y_after_x = up_cos * v.y - up_sin * v.z;
        const float z_after_x = up_sin * v.y + up_cos * v.z;
        return vec3(
            yaw_cos * x_after_x + yaw_sin * z_after_x,
            y_after_x,
            -yaw_sin * x_after_x + yaw_cos * z_after_x
        );
    };

    // 用旋转后的坐标计算包围盒，避免把模型放倒或放到地面以下。
    const point3 first_oriented_position = orient_position(point3(
        obj_attrib.vertices[0],
        obj_attrib.vertices[1],
        obj_attrib.vertices[2]
    ));
    point3 oriented_min = first_oriented_position;
    point3 oriented_max = first_oriented_position;
    for (std::size_t i = 0; i + 2 < obj_attrib.vertices.size(); i += 3) {
        const point3 oriented_position = orient_position(point3(
            obj_attrib.vertices[i + 0],
            obj_attrib.vertices[i + 1],
            obj_attrib.vertices[i + 2]
        ));
        oriented_min.x = fminf(oriented_min.x, oriented_position.x);
        oriented_min.y = fminf(oriented_min.y, oriented_position.y);
        oriented_min.z = fminf(oriented_min.z, oriented_position.z);
        oriented_max.x = fmaxf(oriented_max.x, oriented_position.x);
        oriented_max.y = fmaxf(oriented_max.y, oriented_position.y);
        oriented_max.z = fmaxf(oriented_max.z, oriented_position.z);
    }

    const float obj_height = oriented_max.y - oriented_min.y;
    if (obj_height <= 1e-8f) {
        std::fprintf(stderr, "OBJ has a degenerate vertical extent after orientation.\n");
        cudaFree(device_texture_pixels);
        return 1;
    }

    const point3 oriented_center(
        0.5f * (oriented_min.x + oriented_max.x),
        0.0f,
        0.5f * (oriented_min.z + oriented_max.z)
    );
    const float target_model_height = 1.8f;
    const float model_scale = target_model_height / obj_height;
    constexpr float floor_height = -1.05f;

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

    // 将 tinyobjloader 的分离索引转换为项目使用的 vertex + indices Mesh。
    mesh imported_mesh;
    // 与 imported_mesh 中每个三角形一一对应，保存其 OBJ/MTL 材质编号。
    std::vector<int> imported_material_ids;

    for (const tinyobj::shape_t& obj_shape : obj_shapes) {
        const auto& obj_indices = obj_shape.mesh.indices;

        if (obj_indices.size() % 3 != 0) {
            std::fprintf(stderr, "OBJ indices are not triangulated.\n");
            cudaFree(device_texture_pixels);
            return 1;
        }

        // LoadObj 已要求三角化，因此每 3 个索引对应一个三角形。
        for (std::size_t i = 0; i < obj_indices.size(); i += 3) {
            const std::size_t face_index = i / 3;
            const int material_id =
                (face_index < obj_shape.mesh.material_ids.size())
                    ? obj_shape.mesh.material_ids[face_index]
                    : -1;
            imported_material_ids.push_back(material_id);

            vertex triangle_vertices[3];

            // 逐个读取三角形的三个角点。
            for (int corner = 0; corner < 3; ++corner) {
                const tinyobj::index_t& obj_index = obj_indices[i + corner];

                if (obj_index.vertex_index < 0) {
                    std::fprintf(stderr, "OBJ has an invalid position index.\n");
                    cudaFree(device_texture_pixels);
                    return 1;
                }

                const std::size_t p =
                    static_cast<std::size_t>(obj_index.vertex_index) * 3;

                if (p + 2 >= obj_attrib.vertices.size()) {
                    std::fprintf(stderr, "OBJ position index is out of range.\n");
                    cudaFree(device_texture_pixels);
                    return 1;
                }

                const point3 source_position(
                    obj_attrib.vertices[p + 0],
                    obj_attrib.vertices[p + 1],
                    obj_attrib.vertices[p + 2]
                );
                const point3 oriented_position = orient_position(source_position);
                triangle_vertices[corner].position = point3(
                    (oriented_position.x - oriented_center.x) * model_scale,
                    floor_height + (oriented_position.y - oriented_min.y) * model_scale,
                    (oriented_position.z - oriented_center.z) * model_scale
                );

                // OBJ 的 UV 使用独立索引；缺少 UV 时保留默认值 (0, 0)。
                if (obj_index.texcoord_index >= 0) {
                    const std::size_t t =
                        static_cast<std::size_t>(obj_index.texcoord_index) * 2;

                    if (t + 1 >= obj_attrib.texcoords.size()) {
                        std::fprintf(stderr, "OBJ UV index is out of range.\n");
                        cudaFree(device_texture_pixels);
                        return 1;
                    }

                    triangle_vertices[corner].uv = make_float2(
                        obj_attrib.texcoords[t + 0],
                        obj_attrib.texcoords[t + 1]
                    );
                }

                // OBJ 法线使用独立索引；缺失的法线之后用面法线补齐。
                if (obj_index.normal_index >= 0) {
                    const std::size_t n =
                        static_cast<std::size_t>(obj_index.normal_index) * 3;

                    if (n + 2 >= obj_attrib.normals.size()) {
                        std::fprintf(stderr, "OBJ normal index is out of range.\n");
                        cudaFree(device_texture_pixels);
                        return 1;
                    }

                    triangle_vertices[corner].normal = unit_vector(vec3(
                        obj_attrib.normals[n + 0],
                        obj_attrib.normals[n + 1],
                        obj_attrib.normals[n + 2]
                    ));
                }
            }

            // 顶点法线也乘同一旋转矩阵，确保几何旋转后光照方向一致。
            for (int corner = 0; corner < 3; ++corner) {
                if (!triangle_vertices[corner].normal.near_zero()) {
                    triangle_vertices[corner].normal = unit_vector(
                        orient_direction(triangle_vertices[corner].normal)
                    );
                }
            }

            // 缺少法线时，用三角形两条边的叉积生成几何法线。
            const vec3 face_cross = cross(
                triangle_vertices[1].position - triangle_vertices[0].position,
                triangle_vertices[2].position - triangle_vertices[0].position
            );
            const vec3 face_normal = face_cross.near_zero()
                ? vec3(0.0f, 0.0f, 0.0f)
                : unit_vector(face_cross);

            for (int corner = 0; corner < 3; ++corner) {
                if (triangle_vertices[corner].normal.near_zero()) {
                    triangle_vertices[corner].normal = face_normal;
                }

                // 每个面角先展开为独立顶点，避免 OBJ 的分离索引被错误合并。
                const int new_index =
                    static_cast<int>(imported_mesh.vertices.size());

                imported_mesh.vertices.push_back(triangle_vertices[corner]);
                imported_mesh.indices.push_back(new_index);
            }
        }
    }

    if (!imported_mesh.valid()) {
        std::fprintf(stderr, "Converted OBJ mesh is invalid.\n");
        cudaFree(device_texture_pixels);
        return 1;
    }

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

    auto free_mtl_textures = [&device_mtl_textures]() {
        for (unsigned char* texture : device_mtl_textures) {
            if (texture != nullptr) {
                cudaFree(texture);
            }
        }
    };

    for (std::size_t i = 0; i < obj_materials.size(); ++i) {
        const std::string& texture_name = obj_materials[i].diffuse_texname;
        if (texture_name.empty()) {
            continue;
        }

        // MTL 中的 map_Kd 路径相对于 assets/models 目录。
        const std::string texture_path = obj_directory + texture_name;
        int source_channels = 0;
        unsigned char* host_pixels = stbi_load(
            texture_path.c_str(),
            &mtl_texture_widths[i],
            &mtl_texture_heights[i],
            &source_channels,
            4 // 统一解码为 RGBA，和 GPU 采样器的四通道布局一致。
        );

        if (host_pixels == nullptr) {
            std::fprintf(
                stderr,
                "Failed to load MTL texture %s: %s\n",
                texture_path.c_str(),
                stbi_failure_reason()
            );
            free_mtl_textures();
            cudaFree(device_texture_pixels);
            return 1;
        }

        const std::size_t texture_bytes =
            static_cast<std::size_t>(mtl_texture_widths[i]) *
            mtl_texture_heights[i] * 4;

        cudaError_t upload_error =
            cudaMalloc(&device_mtl_textures[i], texture_bytes);
        if (upload_error == cudaSuccess) {
            upload_error = cudaMemcpy(
                device_mtl_textures[i],
                host_pixels,
                texture_bytes,
                cudaMemcpyHostToDevice
            );
        }

        stbi_image_free(host_pixels);

        if (upload_error != cudaSuccess) {
            std::fprintf(
                stderr,
                "Failed to upload MTL texture %s: %s\n",
                texture_path.c_str(),
                cudaGetErrorString(upload_error)
            );
            free_mtl_textures();
            cudaFree(device_texture_pixels);
            return 1;
        }

        std::printf(
            "Loaded MTL texture: %s (%d x %d)\n",
            texture_path.c_str(),
            mtl_texture_widths[i],
            mtl_texture_heights[i]
        );
    }

    // 不同物体使用不同材质；OBJ 网格和地面分别使用材质 0、1。
    std::vector<material> host_materials;
    host_materials.push_back(make_lambertian(color(0.75f, 0.32f, 0.16f))); // OBJ 默认材质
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

    // 保留 OBJ 自带的材质列表顺序，并将 MTL 的 Kd 转为漫反射材质。
    const int imported_material_base =
        static_cast<int>(host_materials.size());
    for (std::size_t i = 0; i < obj_materials.size(); ++i) {
        const tinyobj::material_t& obj_material = obj_materials[i];
        const color diffuse_color(
            obj_material.diffuse[0],
            obj_material.diffuse[1],
            obj_material.diffuse[2]
        );

        if (device_mtl_textures[i] != nullptr) {
            material textured_material = make_image_lambertian(
                device_mtl_textures[i],
                mtl_texture_widths[i],
                mtl_texture_heights[i]
            );
            // PNG 透明区域以 MTL 的 Kd 作为底色合成。
            textured_material.albedo = diffuse_color;
            host_materials.push_back(textured_material);
        } else {
            host_materials.push_back(make_lambertian(diffuse_color));
        }
    }

    // 每个 BVH 三角形图元只保存三个索引和材质编号，不复制顶点坐标。
    std::vector<shape> host_shapes;
    host_shapes.reserve(scene_mesh.triangle_count());
    for (std::size_t triangle_index = 0;
         triangle_index < scene_mesh.triangle_count();
         ++triangle_index) {
        const std::size_t index_offset = triangle_index * 3;
        int material_index = 1; // 地面使用材质 1。
        if (triangle_index < imported_triangle_count) {
            const int obj_material_id = imported_material_ids[triangle_index];
            if (obj_material_id >= 0 &&
                obj_material_id < static_cast<int>(obj_materials.size())) {
                material_index = imported_material_base + obj_material_id;
            } else {
                material_index = 0; // OBJ 未指定材质时，使用棕色默认材质。
            }
        }
        host_shapes.push_back(make_triangle(
            scene_mesh.indices[index_offset],
            scene_mesh.indices[index_offset + 1],
            scene_mesh.indices[index_offset + 2],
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
            shape_bbox(object, scene_mesh.vertices.data())
        );
    }

    std::vector<bvh_node> host_bvh;
    host_bvh.reserve(host_shapes.size() * 2);
    build_bvh(
        host_bvh,
        host_shapes,
        host_bboxes,
        scene_mesh.vertices.data(),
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
        scene_mesh.vertices.size() * sizeof(vertex)
    );
    cudaMemcpy(
        device_vertices,
        scene_mesh.vertices.data(),
        scene_mesh.vertices.size() * sizeof(vertex),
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
    cudaFree(device_shapes);
    cudaFree(device_vertices);
    cudaFree(device_bvh);
    cudaFree(device_materials);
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
