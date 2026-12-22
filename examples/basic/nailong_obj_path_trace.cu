#ifdef ENABLE_GL_PREVIEW

#include <GL/glew.h>
#include <GLFW/glfw3.h>

#include "../../src/rendering/rasterizer/gl_shader.hpp"
#include "../../src/rendering/rasterizer/gl_post_process.hpp"
#include "../../src/rendering/rasterizer/gl_image_texture.hpp"

#include "../../src/core/input.hpp"

#endif

#include "../../src/rendering/path_tracer/camera.cuh"
#include "../../src/rendering/image_writer.cuh"
#include "../../src/rendering/path_tracer/renderer.cuh"
#include "../../src/geometry/mesh.cuh"
#include "../../src/scene/scene_builder.cuh"
#include "../../src/gpu/cuda/device_scene.cuh"
#include "../../src/gpu/cuda/device_framebuffer.cuh"
#include "../../src/geometry/hittable_list.cuh"
#include "../../src/loading/obj_mesh_loader.cuh"

#define STB_IMAGE_IMPLEMENTATION
#include "../../src/loading/texture_loader.cuh"
#include "../../src/loading/obj_material_loader.cuh"

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>
#include <utility>
#include <algorithm>
#include <cmath>

namespace nailong_scene_config {
struct point3_values {
    float x;
    float y;
    float z;
};

struct color_values {
    float r;
    float g;
    float b;
};

struct sphere_placement {
    point3_values center;
    float radius;
};

constexpr float model_height = 1.8f;
constexpr float model_yaw_degrees = 34.0f;
constexpr float ground_y = -1.05f;
constexpr float ground_half_extent = 8.0f;
constexpr char ground_texture_path[] = "../../assets/textures/nailoong.png";
constexpr char obj_directory[] = "../../assets/models/nailong/";
constexpr char obj_filename[] = "big_nailong.obj";
constexpr char output_image_path[] = "./results/nailong_obj_path_trace.ppm";

constexpr float aspect_ratio = 16.0f / 9.0f;
constexpr int image_width = 1920;
constexpr int samples_per_pixel = 1024;
constexpr int max_depth = 16;
constexpr float vertical_fov_degrees = 38.0f;
constexpr float focus_distance = 7.5f;
constexpr point3_values camera_position{4.0f, 3.0f, 6.0f};
constexpr point3_values camera_target{0.0f, -0.25f, 0.0f};
constexpr point3_values camera_up{0.0f, 1.0f, 0.0f};
constexpr float camera_defocus_angle = 0.0f;

constexpr sphere_placement metal_sphere{{-2.25f, -0.60f, 0.0f}, 0.45f};
constexpr color_values metal_albedo{0.72f, 0.82f, 0.95f};
constexpr float metal_roughness = 0.04f;
constexpr sphere_placement glass_sphere{{2.10f, -0.72f, 0.2f}, 0.33f};
constexpr float glass_index_of_refraction = 1.5f;
constexpr sphere_placement diffuse_sphere{{0.0f, -0.68f, 2.0f}, 0.37f};
constexpr color_values diffuse_albedo{0.22f, 0.65f, 0.30f};

constexpr color_values obj_fallback_albedo{0.75f, 0.32f, 0.16f};
constexpr point3_values area_light_position{0.0f, 3.0f, 0.0f};
constexpr float area_light_radius = 0.6f;
constexpr color_values area_light_emission{4.0f, 4.0f, 4.0f};
constexpr color_values area_light_base_color{0.0f, 0.0f, 0.0f};
constexpr unsigned long long random_seed = 2026ULL;
}

static void configure_nailong_camera(camera& cam) {
    cam.aspect_ratio = nailong_scene_config::aspect_ratio;
    cam.image_width = nailong_scene_config::image_width;
    cam.samples_per_pixel = nailong_scene_config::samples_per_pixel;
    cam.max_depth = nailong_scene_config::max_depth;
    cam.vfov = nailong_scene_config::vertical_fov_degrees;
    cam.lookfrom = point3(
        nailong_scene_config::camera_position.x,
        nailong_scene_config::camera_position.y,
        nailong_scene_config::camera_position.z
    );
    cam.lookat = point3(
        nailong_scene_config::camera_target.x,
        nailong_scene_config::camera_target.y,
        nailong_scene_config::camera_target.z
    );
    cam.vup = point3(
        nailong_scene_config::camera_up.x,
        nailong_scene_config::camera_up.y,
        nailong_scene_config::camera_up.z
    );
    cam.defocus_angle = nailong_scene_config::camera_defocus_angle;
    cam.focus_dist = nailong_scene_config::focus_distance;
    cam.initialize();
}

static void add_nailong_demo_objects(
    scene_builder& scene,
    const sphere_light& area_light
) {
    // 金属球。
    const auto& metal = nailong_scene_config::metal_sphere;
    scene.add_sphere(
        point3(metal.center.x, metal.center.y, metal.center.z),
        metal.radius,
        make_metal(
            color(
                nailong_scene_config::metal_albedo.r,
                nailong_scene_config::metal_albedo.g,
                nailong_scene_config::metal_albedo.b
            ),
            nailong_scene_config::metal_roughness
        )
    );

    // 玻璃球。
    const auto& glass = nailong_scene_config::glass_sphere;
    scene.add_sphere(
        point3(glass.center.x, glass.center.y, glass.center.z),
        glass.radius,
        make_dielectric(nailong_scene_config::glass_index_of_refraction)
    );

    // 漫反射球。
    const auto& diffuse = nailong_scene_config::diffuse_sphere;
    scene.add_sphere(
        point3(diffuse.center.x, diffuse.center.y, diffuse.center.z),
        diffuse.radius,
        make_lambertian(
            color(
                nailong_scene_config::diffuse_albedo.r,
                nailong_scene_config::diffuse_albedo.g,
                nailong_scene_config::diffuse_albedo.b
            )
        )
    );

    // 将采样用的球形光源也加入场景，让它能被相机射线看到。
    scene.add_sphere(
        area_light.center,
        area_light.radius,
        make_emissive_lambertian(
            color(
                nailong_scene_config::area_light_base_color.r,
                nailong_scene_config::area_light_base_color.g,
                nailong_scene_config::area_light_base_color.b
            ),
            area_light.emission
        )
    );
}

static bool build_nailong_mesh(
    obj_mesh_data& converted_obj,
    mesh& scene_mesh,
    size_t& imported_triangle_count,
    std::string& error_message
) {
    // 转移 OBJ 网格的顶点和索引存储，避免再复制一份网格数据。
    mesh& imported_mesh = converted_obj.geometry;
    std::printf(
        "Converted mesh: %zu vertices, %zu triangles\n",
        imported_mesh.vertices.size(),
        imported_mesh.triangle_count()
    );

    scene_mesh = std::move(imported_mesh);
    imported_triangle_count = scene_mesh.triangle_count();

    // 地面四个顶点按朝上法线的绕序排列，并保留原有 UV 对应关系。
    vertex v0(point3(
        -nailong_scene_config::ground_half_extent,
        nailong_scene_config::ground_y,
        -nailong_scene_config::ground_half_extent
    ));
    vertex v1(point3(
        -nailong_scene_config::ground_half_extent,
        nailong_scene_config::ground_y,
        nailong_scene_config::ground_half_extent
    ));
    vertex v2(point3(
        nailong_scene_config::ground_half_extent,
        nailong_scene_config::ground_y,
        nailong_scene_config::ground_half_extent
    ));
    vertex v3(point3(
        nailong_scene_config::ground_half_extent,
        nailong_scene_config::ground_y,
        -nailong_scene_config::ground_half_extent
    ));

    v0.uv = make_float2(0.0f, 0.0f);
    v1.uv = make_float2(0.0f, 1.0f);
    v2.uv = make_float2(1.0f, 1.0f);
    v3.uv = make_float2(1.0f, 0.0f);

    v0.normal = vec3(0.0f, 1.0f, 0.0f);
    v1.normal = vec3(0.0f, 1.0f, 0.0f);
    v2.normal = vec3(0.0f, 1.0f, 0.0f);
    v3.normal = vec3(0.0f, 1.0f, 0.0f);
    scene_mesh.append_quad(v0, v1, v2, v3);

    if (!scene_mesh.valid()) {
        error_message = "Scene mesh indices are invalid.";
        return false;
    }

    error_message.clear();
    return true;
}

static bool add_nailong_mesh_to_scene(
    const mesh& scene_mesh,
    size_t imported_triangle_count,
    const std::vector<int>& imported_material_ids,
    const std::vector<tinyobj::material_t>& obj_materials,
    const obj_material_texture_set& mtl_textures,
    const gpu_texture_image& ground_texture,
    scene_builder& scene,
    std::string& error_message
) {
    // OBJ 网格、地面分别使用 MTL 材质和地面纹理材质。
    const int obj_default_material =
        scene.add_material(make_lambertian(color(
            nailong_scene_config::obj_fallback_albedo.r,
            nailong_scene_config::obj_fallback_albedo.g,
            nailong_scene_config::obj_fallback_albedo.b
        )));
    const int floor_material = scene.add_material(
        make_image_lambertian(
            ground_texture.pixels,
            ground_texture.width,
            ground_texture.height
        )
    );
    const int imported_material_base =
        static_cast<int>(scene.materials().size());

    std::vector<material> converted_obj_materials;
    std::string material_error;
    if (!convert_obj_materials(
            obj_materials,
            mtl_textures,
            converted_obj_materials,
            material_error
        )) {
        error_message = "OBJ material conversion failed: " + material_error;
        return false;
    }

    for (const material& imported_material : converted_obj_materials) {
        scene.add_material(imported_material);
    }

    if (imported_triangle_count > scene_mesh.triangle_count() ||
        imported_material_ids.size() != imported_triangle_count) {
        error_message = "OBJ triangle/material count mismatch.";
        return false;
    }

    std::vector<int> triangle_material_indices(
        scene_mesh.triangle_count(),
        floor_material
    );

    for (size_t triangle_index = 0;
         triangle_index < imported_triangle_count;
         ++triangle_index) {
        const int obj_material_id = imported_material_ids[triangle_index];

        if (obj_material_id >= 0 &&
            obj_material_id < static_cast<int>(obj_materials.size())) {
            triangle_material_indices[triangle_index] =
                imported_material_base + obj_material_id;
        } else {
            triangle_material_indices[triangle_index] = obj_default_material;
        }
    }

    if (!scene.add_mesh(scene_mesh, triangle_material_indices)) {
        error_message = "Failed to add mesh to the scene.";
        return false;
    }

    error_message.clear();
    return true;
}

static bool build_nailong_scene(
    obj_mesh_data& converted_obj,
    const std::vector<tinyobj::material_t>& obj_materials,
    const obj_material_texture_set& mtl_textures,
    const gpu_texture_image& ground_texture,
    const sphere_light& area_light,
    scene_builder& scene,
    mesh& scene_mesh,
    std::string& error_message
) {
    std::vector<int>& imported_material_ids =
        converted_obj.triangle_material_ids;

    size_t imported_triangle_count = 0;
    if (!build_nailong_mesh(
            converted_obj,
            scene_mesh,
            imported_triangle_count,
            error_message
        )) {
        return false;
    }

    if (!add_nailong_mesh_to_scene(
            scene_mesh,
            imported_triangle_count,
            imported_material_ids,
            obj_materials,
            mtl_textures,
            ground_texture,
            scene,
            error_message
        )) {
        return false;
    }

    add_nailong_demo_objects(scene, area_light);

    // 使用网格顶点构建三角形包围盒和 BVH。
    if (!scene.build_acceleration()) {
        error_message = "Failed to build BVH.";
        return false;
    }

    error_message.clear();
    return true;
}

static void print_hdr_stats(const std::vector<float3>& pixels){
    float max_value = 0.0f;
    size_t hdr_pixel_count = 0;
    size_t invalid_pixel_count = 0;
    
    for(const float3& pixel : pixels){
        if(!std::isfinite(pixel.x) || !std::isfinite(pixel.y) || !std::isfinite(pixel.z)){
            invalid_pixel_count++;
            continue;
        }

        const float pixel_max = std::max({pixel.x,pixel.y,pixel.z});
        max_value = std::max(max_value,pixel_max);

        if(pixel_max > 1.0f){
            hdr_pixel_count++;
        }
    }

        std::printf(
        "HDR maximum channel value: %.4f\n",
        max_value
    );

    std::printf(
        "HDR pixels above 1.0: %zu / %zu\n",
        hdr_pixel_count,
        pixels.size()
    );

    std::printf(
        "Invalid pixels: %zu\n",
        invalid_pixel_count
    );
}

#ifdef ENABLE_GL_PREVIEW

// 使用 OpenGL 窗口显示 CUDA 生成的线性 HDR 图片
static bool show_cuda_image(
    const std::vector<float3>& pixels,
    int width,
    int height
) {
    // 检查图像尺寸与像素数量
    if (width <= 0 ||
        height <= 0 ||
        pixels.size() != static_cast<size_t>(width) * height) {

        std::fprintf(stderr, "Invalid CUDA image.\n");
        return false;
    }

    // 确保 float3 按三个连续 float 存储
    static_assert(
        sizeof(float3) == 3 * sizeof(float),
        "Unexpected float3 layout."
    );

    // 初始化 GLFW
    if (!glfwInit()) {
        std::fprintf(stderr, "Failed to initialize GLFW.\n");
        return false;
    }

    // 请求 OpenGL 3.3 Core 上下文
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(
        GLFW_OPENGL_PROFILE,
        GLFW_OPENGL_CORE_PROFILE
    );

    // 创建预览窗口
    GLFWwindow* window = glfwCreateWindow(
        1280,
        720,
        "CUDA Path Tracing Preview",
        nullptr,
        nullptr
    );

    if (window == nullptr) {
        glfwTerminate();
        return false;
    }

    glfwMakeContextCurrent(window);

    // 初始化已有的输入系统
    input app_input;
    app_input.attach(window);

    // 初始化 GLEW
    glewExperimental = GL_TRUE;

    if (glewInit() != GLEW_OK) {
        glfwDestroyWindow(window);
        glfwTerminate();
        return false;
    }

    // 清理 GLEW 初始化后可能遗留的 OpenGL 错误
    while (glGetError() != GL_NO_ERROR) {}

    // 开启垂直同步
    glfwSwapInterval(1);

    // 全屏图像显示无需深度测试和背面剔除
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);

    // 由后处理 Shader 手动执行 sRGB 编码
    glDisable(GL_FRAMEBUFFER_SRGB);

        // 创建通用 HDR 后处理程序
    const GLuint post_program =
        create_shader_program(
            post_vertex_shader_source,
            post_fragment_shader_source
        );

    if (post_program == 0) {
        glfwDestroyWindow(window);
        glfwTerminate();
        return false;
    }

    glUseProgram(post_program);

    // 从纹理单元 0 读取 HDR 图像
    glUniform1i(
        glGetUniformLocation(
            post_program,
            "u_hdr_texture"
        ),
        0
    );

    // CUDA 图像需要垂直翻转
    glUniform1i(
        glGetUniformLocation(
            post_program,
            "u_flip_y"
        ),
        GL_TRUE
    );

    // 使用正常光照显示模式
    glUniform1i(
        glGetUniformLocation(
            post_program,
            "u_debug_mode"
        ),
        0
    );

    // 获取曝光参数位置
    const GLint exposure_location =
        glGetUniformLocation(
            post_program,
            "u_exposure_ev"
        );

    // 获取 Tone Mapping 开关位置
    const GLint tone_mapping_location =
        glGetUniformLocation(
            post_program,
            "u_tone_mapping"
        );

    bool success = true;

        // 限制 GPU 纹理对象的生命周期
    {
        // 创建 OpenGL 浮点纹理
        gl_image_texture cuda_texture;

        // 将 CUDA 下载到 CPU 的 HDR 图像上传到 OpenGL
        if (!cuda_texture.upload(
                pixels.data(),
                width,
                height
            )) {

            std::fprintf(
                stderr,
                "Failed to upload CUDA HDR image.\n"
            );

            success = false;
        }

        // 创建全屏三角形所需的空 VAO
        GLuint fullscreen_vao = 0;

        glGenVertexArrays(
            1,
            &fullscreen_vao
        );

        // 默认曝光和 Tone Mapping 参数
        float exposure_ev = 0.0f;

        bool tone_mapping_enabled = true;

        double last_time = glfwGetTime();

                // ================= 图像显示循环 =================

        while (success && !glfwWindowShouldClose(window)) {

            glfwPollEvents();

            // 获取当前帧输入
            const input_frame frame =
                app_input.consume_frame();

            // 计算帧间隔
            const double current_time = glfwGetTime();

            const float delta_time =
                static_cast<float>(
                    std::min(
                        current_time - last_time,
                        0.1
                    )
                );

            last_time = current_time;

            // ESC 退出预览
            if (frame.is_key_down(key_code::ESCAPE)) {
                glfwSetWindowShouldClose(window, true);
            }

            // 每秒调整 1.5 档曝光
            constexpr float exposure_speed = 1.5f;

            if (frame.is_key_down(key_code::UP)) {
                exposure_ev += exposure_speed * delta_time;
            }

            if (frame.is_key_down(key_code::DOWN)) {
                exposure_ev -= exposure_speed * delta_time;
            }

            // 限制曝光范围
            exposure_ev = std::clamp(
                exposure_ev,
                -6.0f,
                6.0f
            );

            // T 键切换 Tone Mapping
            if (frame.was_key_pressed(key_code::T)) {

                tone_mapping_enabled =
                    !tone_mapping_enabled;

                std::printf(
                    "Tone Mapping: %s\n",
                    tone_mapping_enabled ? "ON" : "OFF"
                );
            }

            // R 键重置显示参数
            if (frame.was_key_pressed(key_code::R)) {
                exposure_ev = 0.0f;
                tone_mapping_enabled = true;
            }

                        // 获取窗口实际帧缓冲尺寸
            int fb_width = 0;
            int fb_height = 0;

            glfwGetFramebufferSize(
                window,
                &fb_width,
                &fb_height
            );

            // 窗口最小化时暂停绘制
            if (fb_width <= 0 || fb_height <= 0) {
                glfwWaitEventsTimeout(0.1);
                continue;
            }

            // 计算保持图像宽高比的缩放系数
            const double display_scale = std::min(
                static_cast<double>(fb_width) / width,
                static_cast<double>(fb_height) / height
            );

            // 计算实际显示尺寸
            const int viewport_width =
                std::max(
                    1,
                    static_cast<int>(width * display_scale)
                );

            const int viewport_height =
                std::max(
                    1,
                    static_cast<int>(height * display_scale)
                );

            // 将图像居中
            const int viewport_x =
                (fb_width - viewport_width) / 2;

            const int viewport_y =
                (fb_height - viewport_height) / 2;

            // 清空整个窗口
            glClearColor(0.03f, 0.03f, 0.03f, 1.0f);

            glClear(GL_COLOR_BUFFER_BIT);

            // 设置等比例显示区域
            glViewport(
                viewport_x,
                viewport_y,
                viewport_width,
                viewport_height
            );

                        // 激活后处理程序
            glUseProgram(post_program);

            // 上传曝光参数
            glUniform1f(
                exposure_location,
                exposure_ev
            );

            // 上传 Tone Mapping 开关
            glUniform1i(
                tone_mapping_location,
                tone_mapping_enabled ? 1 : 0
            );

            // 绑定 CUDA 路径追踪生成的纹理
            cuda_texture.bind(0);

            // 绘制全屏三角形
            glBindVertexArray(fullscreen_vao);

            glDrawArrays(
                GL_TRIANGLES,
                0,
                3
            );

            glBindVertexArray(0);

            // 显示最终图像
            glfwSwapBuffers(window);
        }

        // 释放全屏三角形 VAO
        glDeleteVertexArrays(
            1,
            &fullscreen_vao
        );

    } // cuda_texture 在这里自动释放

    // 删除后处理 Shader Program
    glDeleteProgram(post_program);

    // 销毁窗口与 OpenGL 上下文
    glfwDestroyWindow(window);

    glfwTerminate();

    return success;
}

#endif

int main() {
    const auto start_time = std::chrono::steady_clock::now();
    // 加载图片
    int texture_width = 0;
    int texture_height = 0;
    int source_channels = 0;
    unsigned char* loaded_texture_pixels = nullptr;
    std::string texture_error;

    if(!load_and_upload_rgba_texture(
            nailong_scene_config::ground_texture_path,
            loaded_texture_pixels,
            texture_width,
            texture_height,
            source_channels,
            nullptr,
            texture_error
        )) {
        std::fprintf(stderr, "加载图片失败: %s\n", texture_error.c_str());
        return 1;
    }

    cuda_device_buff device_texture_pixels(loaded_texture_pixels);
    gpu_texture_image ground_texture;
    ground_texture.pixels = device_texture_pixels.get();
    ground_texture.width = texture_width;
    ground_texture.height = texture_height;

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

    const std::string obj_directory = nailong_scene_config::obj_directory;
    const std::string obj_path =
        obj_directory + nailong_scene_config::obj_filename;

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
        return 1;
    }

    auto& obj_attrib = imported_obj.attrib;
    if (obj_attrib.vertices.size() < 3) {
        std::fprintf(stderr, "OBJ contains no vertex positions.\n");
        return 1;
    }

    auto& obj_shapes = imported_obj.shapes;
    auto& obj_materials = imported_obj.materials;

    // 用旋转后的坐标计算包围盒，避免把模型放倒或放到地面以下。
    size_t obj_triangle_count = 0;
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
            nailong_scene_config::model_height,
            nailong_scene_config::ground_y,
            nailong_scene_config::model_yaw_degrees,
            converted_obj,
            conversion_error
        )) {
        std::fprintf(stderr, "OBJ conversion failed: %s\n",
                    conversion_error.c_str());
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
        return 1;
    }

    scene_builder scene;
    const sphere_light area_light(
        point3(
            nailong_scene_config::area_light_position.x,
            nailong_scene_config::area_light_position.y,
            nailong_scene_config::area_light_position.z
        ),
        nailong_scene_config::area_light_radius,
        color(
            nailong_scene_config::area_light_emission.r,
            nailong_scene_config::area_light_emission.g,
            nailong_scene_config::area_light_emission.b
        )
    );

    mesh scene_mesh;
    std::string scene_error;
    if (!build_nailong_scene(
            converted_obj,
            obj_materials,
            mtl_textures,
            ground_texture,
            area_light,
            scene,
            scene_mesh,
            scene_error
        )) {
        std::fprintf(stderr, "Scene build failed: %s\n", scene_error.c_str());
        return 1;
    }

    // 上传索引图元、共享顶点、BVH 和材质到 GPU。
    device_scene gpu_scene;
    std::string upload_error;
    if(!gpu_scene.upload(scene, upload_error)){
        std::fprintf(stderr,"GPU scene上传失败: %s\n",upload_error.c_str());
        return 1;
    }
    hittable_list world = gpu_scene.view;

    // 提高分辨率和每像素随机采样数，降低轮廓边缘的锯齿与采样噪声。
    camera cam;
    configure_nailong_camera(cam);

    const int width = cam.image_width;
    const int height = cam.image_height;
    
    // GPU 渲染输出缓冲区
    device_framebuffer framebuffer;

    // CPU 图像缓冲区
    std::vector<float3> host_output;

    // 渲染及传输错误信息
    std::string render_error;

    if (!render_path_trace(
        cam,
        world,
        area_light,
        nailong_scene_config::random_seed,
        framebuffer,
        render_error
    )) {
        std::fprintf(stderr, "Rendering failed: %s\n", render_error.c_str());
        return 1;
    }

        // 输出 GPU Framebuffer 的显存占用
    std::printf(
        "CUDA Framebuffer: %d x %d, %.2f MiB\n",
        framebuffer.width(),
        framebuffer.height(),
        static_cast<double>(framebuffer.size_bytes())
            / (1024.0 * 1024.0)
    );

    // 将 CUDA 渲染结果从 GPU 下载到 CPU
    if (!framebuffer.download(
            host_output,
            render_error
        )) {

        std::fprintf(
            stderr,
            "Download failed: %s\n",
            render_error.c_str()
        );

        return 1;
    }

    const std::string output_path = nailong_scene_config::output_image_path;
    // 检查 CUDA 路径追踪输出的 HDR 数据
    print_hdr_stats(host_output);

    if (!write_ppm(output_path, host_output, width, height)) {
        std::fprintf(stderr, "Could not write PPM file: %s\n",output_path.c_str());
        return 1;
    }

    const auto end_time = std::chrono::steady_clock::now();
    const double total_seconds = std::chrono::duration<double>(end_time - start_time).count();
    std::printf(
        "Rendered %zu mesh triangles (%zu total shapes) at %d x %d, %d spp, depth %d.\n",
        scene_mesh.triangle_count(),
        scene.shapes().size(),
        cam.image_width,
        cam.image_height,
        cam.samples_per_pixel,
        cam.max_depth
    );
    std::printf("Wrote %s\n", output_path.c_str());
    std::printf("Total program time: %.3f s\n", total_seconds);

#ifdef ENABLE_GL_PREVIEW

    // 在 OpenGL 窗口中显示 CUDA 路径追踪结果
    std::printf("Opening CUDA HDR preview...\n");

    if (!show_cuda_image(
            host_output,
            width,
            height
        )) {

        std::fprintf(
            stderr,
            "CUDA image preview failed.\n"
        );

        return 1;
    }

#endif
    return 0;
}
