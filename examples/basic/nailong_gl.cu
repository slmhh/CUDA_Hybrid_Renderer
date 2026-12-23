// OpenGL
#include <GL/glew.h>
#include <GLFW/glfw3.h>

// 输入、数学库、相机
#include "../../src/core/input.hpp"
#include "../../src/core/math3d.hpp"
#include "../../src/core/orbit_camera.hpp"
#include "../../src/core/frame_stats.hpp"

#include "../../src/platform/gl_window.hpp"
#include "../../src/rendering/rasterizer/raster_renderer.hpp"
#include "../../src/rendering/display/gl_image_texture.hpp"
#include "../../src/rendering/display/post_process_pass.hpp"

// CUDA 基础工具
#include "../../src/gpu/cuda/useful.cuh"
#include "../../src/gpu/cuda/cuda_timer.cuh"

// OBJ 模型加载
#include "../../src/loading/mesh_converter.cuh"


#include "../../src/loading/material_converter.cuh"
#include "../../src/scene/scene_builder.cuh"
#include "../../src/gpu/cuda/device_scene.cuh"
#include "../../src/gpu/cuda/device_framebuffer.cuh"
#include "../../src/rendering/path_tracer/renderer.cuh"
#include "../../src/core/render_benchmark.hpp"

#include <cstring>
#include <cstdio>
#include <algorithm>
#include <vector>
#include <string>
#include <cmath>

enum class render_mode {
    rasterization,
    path_tracing
};

// 将共享的 CPU 网格转换为光栅化顶点。
static void convert_to_gl_mesh_data(
    const mesh& source,
    std::vector<gl_vertex>& vertices,
    std::vector<unsigned int>& indices
) {
    vertices.clear();
    indices.clear();

    // 提前分配容量，避免大量 push_back 导致反复扩容
    vertices.reserve(source.vertices.size());
    indices.reserve(source.indices.size());

    // 转换顶点位置和纹理坐标
    for (const vertex& v : source.vertices) {
        vertices.push_back({
            v.position.x,
            v.position.y,
            v.position.z,
            v.uv.x,
            v.uv.y,
            v.normal.x,
            v.normal.y,
            v.normal.z
        });
    }

    // 原始 Mesh 使用 int 索引
    // OpenGL 当前使用 GL_UNSIGNED_INT
    for (int index : source.indices) {
        indices.push_back(
            static_cast<unsigned int>(index)
        );
    }
}

// 加载 OBJ 模型，并生成 OpenGL 可使用的顶点和索引数据
static bool load_gl_obj(
    const std::string& obj_path,
    float target_height,
    float floor_height,
    float yaw_degrees,
    std::vector<gl_vertex>& vertices,
    std::vector<unsigned int>& indices,
    obj_mesh_source& source,
    obj_mesh_data& converted
){
    std::string warning;
    std::string error;

    // 读取 OBJ 和 MTL
    const bool loaded = load_obj_source(
        obj_path,
        source,
        warning,
        error,
        mtl_mapping::legacy_ns_reflection
    );

    if (!warning.empty()) {
        std::fprintf(
            stderr,
            "OBJ warning: %s\n",
            warning.c_str()
        );
    }

    if (!loaded) {
        std::fprintf(
            stderr,
            "OBJ load failed: %s\n",
            error.c_str()
        );
        return false;
    }
    // 复用原有的模型朝向调整、缩放、居中及法线处理
    if (!convert_obj_mesh(
            source,
            obj_transform{-90.0f, yaw_degrees, target_height, floor_height},
            converted,
            error
        )) {
        std::fprintf(
            stderr,
            "OBJ conversion failed: %s\n",
            error.c_str()
        );
        return false;
    }

    // CPU Mesh -> OpenGL 顶点格式
    convert_to_gl_mesh_data(
        converted.geometry,
        vertices,
        indices
    );

    std::printf(
        "OpenGL Mesh loaded:\n"
        "Vertices: %zu\n"
        "Indices: %zu\n"
        "Triangles: %zu\n",
        vertices.size(),
        indices.size(),
        indices.size() / 3
    );

    return true;
}

int main() {
    // input 必须比回调存活更久。先声明窗口，再声明 GL 资源，使窗口最后释放。
    input app_input;
    gl_window context;
    std::string window_error;
    if (!context.open(1280, 720, "CUDA Hybrid Renderer", window_error)) {
        std::fprintf(stderr, "%s\n", window_error.c_str());
        return 1;
    }
    GLFWwindow* window = context.get();
    app_input.attach(window);

    // 默认启用垂直同步
    bool vsync_enabled = true;

    glfwSwapInterval(vsync_enabled ? 1 : 0);

    // ================= 光照参数 =================

    // 世界空间中从物体指向光源的方向
    // 光源位于模型左侧、上方、前方
    const math3d::vec3 light_direction(
        -0.3f,
        1.0f,
        1.0f
    );

    // PBR 方向光强度
    // 漫反射 BRDF 包含 1/PI，因此提高入射光强度
    constexpr float light_intensity = 3.0f;

    // 略带暖色的方向光
    const math3d::vec3 light_color(
        1.0f * light_intensity,
        0.95f * light_intensity,
        0.9f * light_intensity
    );

    // 环境光，用于近似间接光照
    const math3d::vec3 ambient_color(
        0.25f,
        0.25f,
        0.25f
    );

    // 与 CUDA 离线路径追踪使用相同的初始相机参数
    const orbit_camera initial_camera(
        math3d::vec3(4.0f, 3.0f, 6.0f),
        math3d::vec3(0.0f, -0.25f, 0.0f)
    );

    // 实际参与交互的相机
    orbit_camera cam = initial_camera;

    // 两个渲染后端共享垂直视场角
    constexpr float fov_degrees = 38.0f;

    // OpenGL 透视矩阵使用弧度
    const float fov_y = math3d::radians(fov_degrees);

    // ================= 模型资源路径 =================

    const std::string model_directory =
        "../../assets/models/nailong/";

    const std::string obj_path =
        model_directory + "big_nailong.obj";

    // ================= 加载模型数据 =================

    std::vector<gl_vertex> vertices;
    std::vector<unsigned int> indices;

    // 两个渲染后端共享的 CPU 模型数据
    obj_mesh_source source;
    obj_mesh_data converted;

    // 场景地面高度
    constexpr float ground_y = -1.05f;
    if (!load_gl_obj(
        obj_path,
        1.8f,
        ground_y,
        34.0f,
        vertices,
        indices,
        source,
        converted
    )) {
        return 1;
    }

    // GL 资源随窗口存活，初始化时一次性加载着色器、材质及 uniform 位置。
    const std::string shader_dir = "../../assets/shaders";
    raster_renderer raster(vertices, indices);
    post_process_pass post;
    if (!raster.initialize(shader_dir, {light_direction, light_color, ambient_color},
                           source.materials, converted.triangle_material_ids) ||
        !post.initialize(shader_dir)) {
        std::fprintf(stderr, "Failed to initialize rendering passes.\n");
        return 1;
    }
    int exit_code = 0;

    // ================= 渲染模式 =================

    // 默认使用 OpenGL 光栅化
    render_mode mode = render_mode::rasterization;

    // ================= CUDA 渲染资源 =================

    // 持有 OBJ 材质对应的 GPU 纹理
    obj_material_texture_set cuda_textures(
        source.materials.size()
    );

    // 已转换的 CUDA 材质
    std::vector<material> cuda_materials;

    // GPU 场景，包括几何、材质和 BVH
    device_scene gpu_scene;

    // CUDA 路径追踪输出缓冲区
    device_framebuffer cuda_framebuffer;

    // 用于在 OpenGL 中显示 CUDA 渲染结果
    gl_image_texture cuda_image;

    // CUDA 到 OpenGL 的 CPU 中转缓冲区
    std::vector<float3> host_pixels;

    // CUDA 球形面光源
    const sphere_light area_light(
        point3(0.0f, 3.0f, 0.0f),
        0.6f,
        color(4.0f, 4.0f, 4.0f)
    );

    // ================= CUDA 缓存状态 =================

    // GPU 场景是否已经成功构建
    bool cuda_scene_ready = false;

    // 当前 CUDA 图像是否有效
    bool cuda_image_valid = false;

    // 上一次构建 BVH 时使用的模型矩阵
    math3d::mat4 cached_model{};

    // 上一次路径追踪时使用的视图矩阵
    math3d::mat4 cached_view{};

    // 上一次路径追踪对应的窗口尺寸
    int cached_width = 0;
    int cached_height = 0;

    // 当前路径追踪配置
    path_trace_settings cuda_settings;

    // 默认配置，用于恢复初始参数
    const path_trace_settings default_cuda_settings{};

    // CUDA Kernel 性能计时器
    cuda_timer kernel_timer;

    // 自动化性能测试管理器
    render_benchmark benchmark;

    // 保存本次性能测量结果
    path_trace_profile profile{};

    // 当前是否执行性能测量
    bool profiling = false;

    // 记录端到端计时起点
    double profile_start_time = 0.0;

    // 初始曝光补偿为 0 档，亮度倍率为 1
    float exposure_ev = 0.0f;

    // 默认开启 Reinhard 色调映射
    bool tone_mapping_enabled = true;

    // OpenGL 和 CUDA 共用的场景物体参数
    const std::vector<solid_object> solid_objects = {

        // 灰色地面
        {
            solid_type::plane,
            {0.0f, ground_y, 0.0f},
            {8.0f, 1.0f, 8.0f},
            {0.45f, 0.48f, 0.52f},
            0.85f,
            0.0f
        },

        // 左侧银色金属球
        {
            solid_type::sphere,
            {-2.25f, -0.60f, 0.0f},
            {0.45f, 0.45f, 0.45f},
            {0.72f, 0.82f, 0.95f},
            0.30f,
            1.0f
        },

        // 前方绿色球
        {
            solid_type::sphere,
            {0.0f, -0.68f, 2.0f},
            {0.37f, 0.37f, 0.37f},
            {0.22f, 0.65f, 0.30f},
            0.90f,
            0.0f
        },

        // 右侧红色光滑球
        {
            solid_type::sphere,
            {2.10f, -0.72f, 0.20f},
            {0.33f, 0.33f, 0.33f},
            {0.90f, 0.20f, 0.08f},
            0.18f,
            0.0f
        }
    };

    // ================= 模型变换参数 =================
    // 模型在世界空间中的位置
    math3d::vec3 model_position(0.0f, 0.0f, 0.0f);

    // 模型绕 Y 轴的旋转角度，单位为弧度
    float model_rotation_y = 0.0f;

    // 保持奶龙模型的原始长宽高比例
    const math3d::vec3 initial_scale(1.0f, 1.0f, 1.0f);
    math3d::vec3 model_scale = initial_scale;

    // 每秒移动2个世界坐标单位
    constexpr float move_speed = 2.0f;

    // 每秒旋转90度
    const float rotate_speed = math3d::radians(90.0f);

    // 上一帧的时间，用于计算帧时间
    double last_time = glfwGetTime();
    // 实时 FPS 和平均帧耗时统计
    frame_stats stats(last_time);
    // 当前材质调试模式
    int debug_mode = 0;

    // 各模式对应的名称
    const char* debug_mode_names[] = {
        "Cook-Torrance GGX",
        "Base Color",
        "Roughness",
        "Metallic"
    };

    // 构建 CUDA 场景并上传到 GPU
    // 仅在首次进入 CUDA 或模型发生变换时调用
    auto rebuild_cuda_scene = [&](
        const math3d::mat4& model,
        std::string& error_message
    ) -> bool {

        // ================= 加载 OBJ 材质 =================

        // 贴图只需要加载一次
        if (cuda_materials.empty()) {

            if (!upload_obj_material_textures(
                    source.materials,
                    cuda_textures,
                    error_message
                )) {
                return false;
            }

            if (!convert_obj_materials(
                    source.materials,
                    cuda_textures,
                    cuda_materials,
                    error_message
                )) {
                cuda_textures.release();
                cuda_materials.clear();
                return false;
            }
        }

        // ================= 创建 CPU 场景 =================

        scene_builder scene;

        // 复制原始 Mesh，避免反复修改原始顶点
        mesh world_mesh = converted.geometry;

        // 保留每个三角形关联的材质编号
        std::vector<int> material_ids =
            converted.triangle_material_ids;

        // 按照 OBJ 材质顺序注册
        for (const material& mat : cuda_materials) {
            scene.add_material(mat);
        }

        // 没有指定材质的三角形使用默认材质
        const int default_material = scene.add_material(
            make_lambertian(color(0.8f, 0.8f, 0.8f))
        );

        for (int& id : material_ids) {
            if (id < 0 ||
                id >= static_cast<int>(cuda_materials.size())) {
                id = default_material;
            }
        }

        // ================= 模型变换 =================

        for (vertex& v : world_mesh.vertices) {

            // 顶点位置转换到世界空间
            const math3d::vec4 p =
                model * math3d::vec4(
                    v.position.x,
                    v.position.y,
                    v.position.z,
                    1.0f
                );

            v.position = point3(p.x, p.y, p.z);

            // 法线只受旋转和缩放影响
            const math3d::vec4 n =
                model * math3d::vec4(
                    v.normal.x,
                    v.normal.y,
                    v.normal.z,
                    0.0f
                );

            const vec3 transformed_normal(n.x, n.y, n.z);

            if (!transformed_normal.near_zero()) {
                v.normal = unit_vector(transformed_normal);
            }
        }

        // ================= 添加地面和球体 =================

        for (const solid_object& object : solid_objects) {

            const auto& pos = object.position;
            const auto& scale = object.scale;
            const auto& rgb = object.base_color;

            // 创建与 OpenGL 对应的 PBR 材质
            material mat = make_pbr_material(
                color(rgb.x, rgb.y, rgb.z)
            );

            mat.roughness = object.roughness;
            mat.metallic = object.metallic;

            if (object.type == solid_type::sphere) {

                // 当前球体使用等比例缩放
                scene.add_sphere(
                    point3(pos.x, pos.y, pos.z),
                    scale.x,
                    mat
                );
            }
            else {

                // 创建地面的一个顶点
                auto make_corner = [&](float x, float z) {

                    vertex v(point3(
                        pos.x + x * scale.x,
                        pos.y,
                        pos.z + z * scale.z
                    ));

                    // 地面法线朝上
                    v.normal = vec3(0.0f, 1.0f, 0.0f);

                    return v;
                };

                // 一个四边形由两个三角形组成
                world_mesh.append_quad(
                    make_corner(-1.0f, -1.0f),
                    make_corner(-1.0f,  1.0f),
                    make_corner( 1.0f,  1.0f),
                    make_corner( 1.0f, -1.0f)
                );

                const int floor_material =
                    scene.add_material(mat);

                // 地面的两个三角形使用同一个材质
                material_ids.push_back(floor_material);
                material_ids.push_back(floor_material);
            }
        }

        // ================= 添加球形面光源 =================

        scene.add_sphere(
            area_light.center,
            area_light.radius,
            make_emissive_lambertian(
                color(0.0f, 0.0f, 0.0f),
                area_light.emission
            )
        );

        // ================= 添加三角形 Mesh =================

        if (!scene.add_mesh(world_mesh, material_ids)) {
            error_message = "Failed to add CUDA mesh.";
            return false;
        }

        // ================= 构建 BVH =================

        if (!scene.build_acceleration()) {
            error_message = "Failed to build CUDA BVH.";
            return false;
        }

        // ================= 上传 GPU =================

        if (!gpu_scene.upload(scene, error_message)) {
            return false;
        }

        std::printf(
            "CUDA scene rebuilt: %zu shapes, %zu BVH nodes\n",
            scene.shapes().size(),
            scene.bvh_nodes().size()
        );

        return true;
    };

    // 根据当前相机和窗口尺寸生成 CUDA HDR 图像
    auto render_cuda_image = [&](
        int framebuffer_width,
        int framebuffer_height,
        std::string& error_message
    ) -> bool {
        // ================= 设置预览分辨率 =================
        // 保持原始窗口宽高比
        const float aspect =
            static_cast<float>(framebuffer_width)
            / static_cast<float>(framebuffer_height);

        // 根据用户设置动态调整内部渲染分辨率
        const float resolution_scale = std::min({
            cuda_settings.resolution_scale,
            1920.0f / framebuffer_width,
            1080.0f / framebuffer_height
        });

        const int render_width = std::max(
            1,
            static_cast<int>(
                framebuffer_width * resolution_scale
            )
        );

        // ================= 同步相机 =================

        const math3d::vec3 eye = cam.position();
        const math3d::vec3 target = cam.target();

        camera trace_camera;

        trace_camera.image_width = render_width;
        trace_camera.aspect_ratio = aspect;

        // 使用与 OpenGL 一致的垂直视场角
        trace_camera.vfov = fov_degrees;

        // 摄像机位置
        trace_camera.lookfrom = point3(
            eye.x,
            eye.y,
            eye.z
        );

        // 摄像机观察目标
        trace_camera.lookat = point3(
            target.x,
            target.y,
            target.z
        );

        trace_camera.vup = vec3(0.0f, 1.0f, 0.0f);

        // 对焦距离
        trace_camera.focus_dist =
            math3d::length(eye - target);

        // 暂时关闭景深，使两种模式的视角一致
        trace_camera.defocus_angle = 0.0f;

        // 路径追踪参数
        trace_camera.samples_per_pixel = cuda_settings.spp;
        trace_camera.max_depth = cuda_settings.max_depth;

        // 计算相机坐标系、图像高度和像素步长
        trace_camera.initialize();

        // ================= 启动 CUDA Kernel =================
        // 记录 CPU 侧渲染调用起点
        const double render_cpu_start = profiling ? glfwGetTime() : 0.0;
        if (!render_path_trace(
            trace_camera,
            gpu_scene.view(),
            area_light,
            2026ULL,
            cuda_framebuffer,
            error_message,

            profiling ? &kernel_timer : nullptr,
            profiling ? &profile.kernel_ms : nullptr
        )) {
            return false;
        }

        // CPU 侧测量包含 Kernel 提交和同步等待
        if (profiling) {
            profile.render_cpu_ms =
                (glfwGetTime() - render_cpu_start)
                * 1000.0;
        }

        // ================= GPU -> CPU =================

        const double download_start =
            profiling ? glfwGetTime() : 0.0;

        if (!cuda_framebuffer.download(
                host_pixels,
                error_message
            )) {
            return false;
        }

        if (profiling) {

            // glfwGetTime 返回秒，乘以 1000 转换为毫秒
            profile.download_ms =
                (glfwGetTime() - download_start) * 1000.0;

            // 当前 HDR 图像的数据量
            profile.image_bytes =
                host_pixels.size() * sizeof(float3);
        }

        // ================= CPU -> OpenGL =================
        glActiveTexture(GL_TEXTURE0);
        const double upload_start = profiling ? glfwGetTime() : 0.0;

        if (!cuda_image.upload(
                host_pixels.data(),
                trace_camera.image_width,
                trace_camera.image_height
            )) {

            error_message =
                "Failed to upload CUDA HDR image.";

            return false;
        }

        if (profiling) {
            // 等待 OpenGL 完成已提交的工作
            glFinish();
            profile.upload_ms =
                (glfwGetTime() - upload_start) * 1000.0;
        }
        else{
            std::printf(
                "CUDA rendered: %d x %d, %d spp, "
                "depth %d, scale %.0f%%\n",
    
                trace_camera.image_width,
                trace_camera.image_height,
    
                cuda_settings.spp,
                cuda_settings.max_depth,
    
                resolution_scale * 100.0f
            );
        }

        return true;
    };

    // 测试完成或取消后恢复原始渲染状态
    auto restore_benchmark = [&]() {

        // 恢复原始渲染配置
        cuda_settings = benchmark.saved_settings();

        // 恢复垂直同步
        vsync_enabled = benchmark.saved_vsync();

        glfwSwapInterval(
            vsync_enabled ? 1 : 0
        );

        // 原来的测试图像已经不再适用
        cuda_image_valid = false;

        profiling = false;

        // 重置测试状态
        benchmark.reset();

        // 避免测试耗时影响正常 FPS 统计
        last_time = glfwGetTime();

        stats.reset(last_time);
    };

    // CUDA 场景构建或渲染失败时，恢复到可交互的 OpenGL 模式。
    // stage 用于标识失败阶段，error_message 保存具体错误信息。
    auto fallback_to_rasterization = [&](
        const char* stage,
        const std::string& error_message
    ) {
        // 输出失败原因，方便定位 CUDA 错误
        std::fprintf(
            stderr,
            "CUDA %s failed: %s\n",
            stage,
            error_message.c_str()
        );

        // 自动测试期间发生错误，需要恢复原始渲染参数和 VSync
        if (benchmark.running()) {
            std::fprintf(
                stderr,
                "Benchmark aborted due to CUDA failure.\n"
            );

            restore_benchmark();
        }
        else {
            // 普通渲染或单次性能测试失败
            profiling = false;
            cuda_image_valid = false;

            // 避免失败耗时影响后续帧率统计
            last_time = glfwGetTime();
            stats.reset(last_time);
        }

        // 回退到 OpenGL 光栅化
        mode = render_mode::rasterization;

        // 立即更新窗口标题，避免仍然显示 CUDA 模式
        glfwSetWindowTitle(
            window,
            "OpenGL Rasterization"
        );
    };

    // ===================== 主循环 =========================
    while(!glfwWindowShouldClose(window)){
        glfwPollEvents();
        input_frame frame = app_input.consume_frame();
        // ================= 自动化 Benchmark =================
        if (frame.was_key_pressed(key_code::B)) {
            // 测试期间再次按 B，取消测试
            if (benchmark.running()) {
                std::printf("Benchmark cancelled.\n");
                restore_benchmark();
                continue;
            }

            // 只允许在 CUDA 模式下开始测试
            if (mode == render_mode::path_tracing) {
                int width = 0;
                int height = 0;

                glfwGetFramebufferSize(
                    window,
                    &width,
                    &height
                );

                if (width > 0 && height > 0) {
                    // 保存原始配置并启动状态机
                    benchmark.start(
                        cuda_settings,
                        vsync_enabled,
                        width,
                        height
                    );

                    // 性能测试期间关闭垂直同步
                    vsync_enabled = false;

                    glfwSwapInterval(0);
                }
            }
            else {

                std::printf(
                    "Switch to CUDA mode before benchmarking.\n"
                );
            }
        }

        // 测试期间冻结场景和手动参数输入
        if (benchmark.running()) {

            // 保留 ESC 退出功能
            if (frame.is_key_down(key_code::ESCAPE)) {

                restore_benchmark();

                glfwSetWindowShouldClose(window, true);

                break;
            }

            // 清空本帧交互输入，防止相机和模型变化
            frame = {};

            // 应用当前测试配置
            cuda_settings = benchmark.settings();
        }

        // ================= 渲染模式切换 =================

        if (frame.was_key_pressed(key_code::M)) {

            mode = (mode == render_mode::rasterization)
                ? render_mode::path_tracing
                : render_mode::rasterization;

            // 切换渲染后端后重新统计帧率
            stats.reset(glfwGetTime());

            const char* mode_name =
                mode == render_mode::rasterization
                ? "OpenGL Rasterization"
                : "CUDA Path Tracing";

            std::printf("Render mode: %s\n", mode_name);

            glfwSetWindowTitle(window, mode_name);
        }

        // 当前帧是否使用 CUDA
        const bool use_cuda =
            mode == render_mode::path_tracing;

        // ================= CUDA 路径追踪参数控制 =================
        if (use_cuda) {
            // 保存修改前的参数，用于判断是否需要重新渲染
            const path_trace_settings previous_settings =
                cuda_settings;

            // ================= SPP 控制 =================
            // 1 键：采样数减半
            if (frame.was_key_pressed(key_code::NUM_1)) {

                cuda_settings.spp = std::max(
                    1,
                    cuda_settings.spp / 2
                );
            }

            // 2 键：采样数翻倍
            if (frame.was_key_pressed(key_code::NUM_2)) {

                cuda_settings.spp = std::min(
                    1024,
                    cuda_settings.spp * 2
                );
            }

            // ================= 路径深度控制 =================

            // 3 键：减少一次路径迭代
            if (frame.was_key_pressed(key_code::NUM_3)) {

                cuda_settings.max_depth = std::max(
                    1,
                    cuda_settings.max_depth - 1
                );
            }

            // 4 键：增加一次路径迭代
            if (frame.was_key_pressed(key_code::NUM_4)) {

                cuda_settings.max_depth = std::min(
                    32,
                    cuda_settings.max_depth + 1
                );
            }

            // ================= 分辨率控制 =================

            // 5 键：降低内部渲染分辨率
            if (frame.was_key_pressed(key_code::NUM_5)) {

                cuda_settings.resolution_scale = std::max(
                    0.25f,
                    cuda_settings.resolution_scale - 0.25f
                );
            }

            // 6 键：提高内部渲染分辨率
            if (frame.was_key_pressed(key_code::NUM_6)) {

                cuda_settings.resolution_scale = std::min(
                    1.0f,
                    cuda_settings.resolution_scale + 0.25f
                );
            }

            // ================= 恢复默认参数 =================

            if (frame.was_key_pressed(key_code::NUM_0)) {

                cuda_settings = default_cuda_settings;
            }

            // ================= 参数变化检测 =================

            const bool settings_changed =
                previous_settings.spp != cuda_settings.spp ||

                previous_settings.max_depth !=
                    cuda_settings.max_depth ||

                previous_settings.resolution_scale !=
                    cuda_settings.resolution_scale;

            if (settings_changed) {

                // 路径追踪结果已经失效，需要重新渲染
                cuda_image_valid = false;

                std::printf(
                    "CUDA settings: %d spp, depth %d, scale %.0f%%\n",
                    cuda_settings.spp,
                    cuda_settings.max_depth,
                    cuda_settings.resolution_scale * 100.0f
                );
            }
        }

        // 按下鼠标中键，循环切换材质调试视图
        if (!use_cuda && frame.was_mouse_pressed(mouse_button::MIDDLE)) {
            debug_mode = (debug_mode + 1) % 4;

            std::printf(
                "Debug mode: %s\n",
                debug_mode_names[debug_mode]
            );
        }

        // 获取当前时间，单位为秒
        const double current_time = glfwGetTime();

        // 计算上一帧到当前帧经过的时间
        // 限制最大时间步长，避免窗口卡顿后物体突然跳动
        const float delta_time = static_cast<float>(
            std::min(current_time - last_time, 0.1)
        );

        last_time = current_time;

        // V 键切换垂直同步
        if (frame.was_key_pressed(key_code::V)) {

            vsync_enabled = !vsync_enabled;

            glfwSwapInterval(
                vsync_enabled ? 1 : 0
            );

            // 切换同步模式后，重新开始帧率统计
            stats.reset(glfwGetTime());

            std::printf(
                "VSync: %s\n",
                vsync_enabled ? "ON" : "OFF"
            );
        }

        // ================= HDR 曝光控制 =================

        // 每秒调整 1.5 档曝光
        constexpr float exposure_speed = 1.5f;

        if (frame.is_key_down(key_code::UP)) {
            exposure_ev += exposure_speed * delta_time;
        }

        if (frame.is_key_down(key_code::DOWN)) {
            exposure_ev -= exposure_speed * delta_time;
        }

        // 限制曝光变化范围
        exposure_ev = std::clamp(
            exposure_ev,
            -6.0f,
            6.0f
        );

        // T 键切换 Tone Mapping
        if (frame.was_key_pressed(key_code::T)) {
            tone_mapping_enabled = !tone_mapping_enabled;

            std::printf(
                "Tone Mapping: %s, EV: %.2f\n",
                tone_mapping_enabled ? "ON" : "OFF",
                exposure_ev
            );
        }

        if (frame.is_key_down(key_code::ESCAPE)) {
            glfwSetWindowShouldClose(window, true);
        }

        // 获取窗口逻辑尺寸，和 GLFW 鼠标坐标使用相同单位
        int window_height = 0;
        glfwGetWindowSize(window, nullptr, &window_height);

        // 获取本帧累计鼠标位移
        const float dx = static_cast<float>(frame.cursor_dx);
        const float dy = static_cast<float>(frame.cursor_dy);

        // R 键恢复初始相机
        if (frame.was_key_pressed(key_code::R)) {
            cam = initial_camera;

            // 恢复默认曝光参数
            exposure_ev = 0.0f;
            tone_mapping_enabled = true;

            model_position = math3d::vec3(0.0f, 0.0f, 0.0f);
            model_rotation_y = 0.0f;
            model_scale = initial_scale;
        }
        else {
            // 当前帧的移动距离和旋转角度
            const float move_step = move_speed * delta_time;
            const float rotate_step = rotate_speed * delta_time;

            // A / D 控制模型沿世界 X 轴移动
            if (frame.is_key_down(key_code::A)) {
                model_position.x -= move_step;
            }

            if (frame.is_key_down(key_code::D)) {
                model_position.x += move_step;
            }

            // W / S 控制模型沿世界 Z 轴移动
            if (frame.is_key_down(key_code::W)) {
                model_position.z -= move_step;
            }

            if (frame.is_key_down(key_code::S)) {
                model_position.z += move_step;
            }

            // Q / E 控制模型绕 Y 轴旋转
            if (frame.is_key_down(key_code::Q)) {
                model_rotation_y += rotate_step;
            }

            if (frame.is_key_down(key_code::E)) {
                model_rotation_y -= rotate_step;
            }

            // ================= 模型缩放 =================

            // 每秒缩放一倍所对应的指数速度
            constexpr float scale_speed = 1.0f;

            // 缩放方向
            float scale_direction = 0.0f;

            // 左方向键缩小
            if (frame.is_key_down(key_code::LEFT)) {
                scale_direction -= 1.0f;
            }

            // 右方向键放大
            if (frame.is_key_down(key_code::RIGHT)) {
                scale_direction += 1.0f;
            }

            if (scale_direction != 0.0f) {

                // 指数缩放，保持不同帧率下的缩放速度一致
                const float factor = std::exp2(
                    scale_direction * scale_speed * delta_time
                );

                // 限制模型缩放范围
                const float new_scale = std::clamp(
                    model_scale.x * factor,
                    0.1f,
                    5.0f
                );

                // 三个轴等比例缩放，避免模型变形
                model_scale = math3d::vec3(
                    new_scale,
                    new_scale,
                    new_scale
                );
            }

            // 左键拖动：旋转相机
            if (frame.is_mouse_down(mouse_button::LEFT)
                && !frame.was_mouse_pressed(mouse_button::LEFT)) {

                cam.rotate(dx, dy);
            }

            // 右键拖动：平移相机
            else if (frame.is_mouse_down(mouse_button::RIGHT)
                    && !frame.was_mouse_pressed(mouse_button::RIGHT)) {

                cam.pan(dx, dy, fov_y, window_height);
            }

            // 滚轮：推拉相机
            if (frame.scroll_dy != 0.0) {
                cam.dolly(static_cast<float>(frame.scroll_dy));
            }
        }

        int current_fb_width = 0;
        int current_fb_height = 0;
        glfwGetFramebufferSize(
            window,
            &current_fb_width,
            &current_fb_height
        );

        // 测试过程中窗口尺寸变化会破坏实验条件
        if (benchmark.running() &&
            benchmark.window_changed(
                current_fb_width,
                current_fb_height
            )) {

            std::printf(
                "Benchmark cancelled: window size changed.\n"
            );

            restore_benchmark();

            continue;
        }

        // 最小化时暂停渲染和性能统计
        if (current_fb_width <= 0 || current_fb_height <= 0) {

            glfwWaitEventsTimeout(0.1);

            // 避免将最小化等待时间计入正常渲染帧率
            last_time = glfwGetTime();
            stats.reset(last_time);

            continue;
        }

        // 根据帧缓冲区尺寸计算宽高比
        const float aspect =
            static_cast<float>(current_fb_width)
            / static_cast<float>(current_fb_height);

        // ================= 奶龙模型变换 =================

        // 模型整体平移
        const math3d::mat4 translation =
            math3d::translate(model_position);

        // 绕 Y 轴旋转
        const math3d::mat4 rotation =
            math3d::rotate_y(model_rotation_y);

        // 等比例缩放
        const math3d::mat4 scaling =
            math3d::scale(model_scale);

        // 将模型脚底移动到坐标原点
        const math3d::mat4 to_origin =
            math3d::translate(
                math3d::vec3(0.0f, -ground_y, 0.0f)
            );

        // 将模型脚底恢复到原来的高度
        const math3d::mat4 from_origin =
            math3d::translate(
                math3d::vec3(0.0f, ground_y, 0.0f)
            );

        // 围绕模型脚底进行旋转和缩放
        const math3d::mat4 model =
            translation
            * from_origin
            * rotation
            * scaling
            * to_origin;

        // 每一帧根据最新相机状态生成视图矩阵
        const math3d::mat4 view = cam.view_matrix();

        // 生成透视投影矩阵
        const math3d::mat4 projection = math3d::perspective(
            fov_y,
            aspect,
            0.1f,
            100.0f
        );


        // ==============================================
        // Pass 1：场景渲染
        // 将线性 PBR 光照结果写入 HDR 帧缓冲
        // ==============================================

        raster_stats draw_stats{};
        if (!use_cuda) {
            const raster_frame frame_data{current_fb_width, current_fb_height,
                                          model, view, projection, cam.position(), debug_mode};
            if (!raster.draw(frame_data, solid_objects, draw_stats)) {
                std::fprintf(stderr, "Raster render failed at %d x %d.\n",
                             current_fb_width, current_fb_height);
                exit_code = 1;
                break;
            }
        } else {
            // 判断模型矩阵是否发生变化
            const bool model_changed =
                !cuda_scene_ready ||
                std::memcmp(
                    cached_model.m,
                    model.m,
                    sizeof(model.m)
                ) != 0;

            // 判断相机矩阵是否发生变化
            const bool camera_changed =
                std::memcmp(
                    cached_view.m,
                    view.m,
                    sizeof(view.m)
                ) != 0;

            // 判断窗口尺寸是否发生变化
            const bool resolution_changed =
                cached_width != current_fb_width ||
                cached_height != current_fb_height;

            std::string cuda_error;

            // ================= 更新 CUDA 场景 =================
            if(model_changed){
                // 旧场景和旧图像已经失效
                cuda_scene_ready = false;
                cuda_image_valid = false;

                if(!rebuild_cuda_scene(model, cuda_error)){
                    fallback_to_rasterization("scene rebuild",cuda_error);
                    continue;
                }

                cached_model = model;
                cuda_scene_ready = true;
            }

            // ================= 判断是否需要重新渲染 =================
            // 手动单次测试，或者自动化连续测试
            profiling = benchmark.running() || frame.was_key_pressed(key_code::P);
            if (profiling) {
                // 清空上一次的性能数据
                profile = {};

                // 强制让旧图像缓存失效
                cuda_image_valid = false;

                // 等待之前的 OpenGL 绘制完成
                // 避免上一帧的任务影响本次测量
                glFinish();

                // 开始测量端到端渲染耗时
                profile_start_time = glfwGetTime();
            }

            const bool need_render =
                !cuda_image_valid ||
                camera_changed ||
                resolution_changed;

            if (need_render) {
                cuda_image_valid = false;

                if(!render_cuda_image(
                        current_fb_width,
                        current_fb_height,
                        cuda_error
                )){
                    fallback_to_rasterization("rendering",cuda_error);
                    continue;
                }

                // 只有渲染成功后才更新缓存状态
                cached_view = view;
                cached_width = current_fb_width;
                cached_height = current_fb_height;

                cuda_image_valid = true;
            }
        }

        // ==============================================
        // Pass 2：后处理
        // HDR -> Exposure -> Tone Mapping -> sRGB
        // ==============================================

        const GLuint display_texture = use_cuda ? cuda_image.id() : raster.color_texture();
        post.draw(display_texture, {0, 0, current_fb_width, current_fb_height},
                  {exposure_ev, tone_mapping_enabled, use_cuda, use_cuda ? 0 : debug_mode});
        ++draw_stats.draw_calls;
        glfwSwapBuffers(window);
        // ================= 输出性能测试报告 =================
        if (use_cuda && profiling) {
            // 从开始渲染到窗口交换缓冲区返回
            profile.total_ms =
                (glfwGetTime() - profile_start_time) * 1000.0;

            // ================= 自动 Benchmark 统计 =================
            if (benchmark.running()) {
                // 提交本次性能数据并推进状态机
                benchmark.submit(
                    profile,
                    cuda_image.width(),
                    cuda_image.height()
                );

                profiling = false;

                // 所有测试配置完成
                if (benchmark.finished()) {

                    benchmark.print_report();

                    restore_benchmark();
                }

                // 自动测试期间跳过原来的单次 P 键报告
                continue;
            }

            // 单张图像大小，单位 MiB
            const double image_mib =
                static_cast<double>(profile.image_bytes)
                / (1024.0 * 1024.0);

            // D2H 有效带宽，单位 GB/s
            const double download_bandwidth =
                profile.download_ms > 0.0
                ? profile.image_bytes /
                    (profile.download_ms * 1.0e6)
                : 0.0;

            // OpenGL 上传有效带宽，单位 GB/s
            const double upload_bandwidth =
                profile.upload_ms > 0.0
                ? profile.image_bytes /
                    (profile.upload_ms * 1.0e6)
                : 0.0;

            // 单次完整更新耗时对应的理论更新率
            const double update_rate =
                profile.total_ms > 0.0
                ? 1000.0 / profile.total_ms
                : 0.0;

            // 数据中转耗时占比
            const double transfer_percentage =
                profile.total_ms > 0.0
                ? (profile.download_ms + profile.upload_ms)
                    / profile.total_ms * 100.0
                : 0.0;

            std::printf(
                "\n"
                "========== CUDA Render Profile ==========\n"
                "Resolution       : %d x %d\n"
                "SPP              : %d\n"
                "Max Depth        : %d\n"
                "HDR Image Size   : %.2f MiB\n"
                "-----------------------------------------\n"
                "Kernel Time      : %.4f ms\n"
                "Host Call Time   : %.4f ms\n"
                "D2H Time         : %.4f ms\n"
                "GL Upload Time   : %.4f ms\n"
                "End-to-End Time  : %.4f ms\n"
                "-----------------------------------------\n"
                "D2H Bandwidth    : %.2f GB/s\n"
                "Upload Bandwidth : %.2f GB/s\n"
                "Transfer Ratio   : %.2f %%\n"
                "Update Rate      : %.2f Hz\n"
                "VSync            : %s\n"
                "=========================================\n\n",

                cuda_image.width(),
                cuda_image.height(),

                cuda_settings.spp,
                cuda_settings.max_depth,

                image_mib,

                profile.kernel_ms,
                profile.render_cpu_ms,
                profile.download_ms,
                profile.upload_ms,
                profile.total_ms,

                download_bandwidth,
                upload_bandwidth,
                transfer_percentage,
                update_rate,

                vsync_enabled ? "ON" : "OFF"
            );

            // 本次性能测试结束
            profiling = false;
        }

        // ================= 实时性能统计 =================

        // 每完成一帧更新计数，每 0.5 秒刷新一次标题
        if (stats.update(glfwGetTime())) {

            char title[512] = {};

            // CUDA 模式显示路径追踪参数
            if (use_cuda) {

                std::snprintf(
                    title,
                    sizeof(title),

                    "CUDA Hybrid Renderer | CUDA Path Tracing"
                    " | %dx%d"
                    " | %d SPP"
                    " | Depth %d"
                    " | Scale %.0f%%"
                    " | Display %.1f FPS"
                    " | EV %.1f"
                    " | TM %s",

                    // 实际 CUDA 输出分辨率
                    cuda_image.width(),
                    cuda_image.height(),

                    // 当前路径追踪参数
                    cuda_settings.spp,
                    cuda_settings.max_depth,

                    // 根据实际输出宽度计算缩放比例
                    100.0 * cuda_image.width() / current_fb_width,

                    stats.fps(),
                    exposure_ev,

                    tone_mapping_enabled ? "ON" : "OFF"
                );
            }
            else {
                std::snprintf(
                    title,
                    sizeof(title),

                    "CUDA Hybrid Renderer | %s | %dx%d"
                    " | Display %.1f FPS | %.2f ms"
                    " | %zu Tris | %u Draws"
                    " | EV %.1f | TM %s | VSync %s",

                    // 当前渲染后端和显示模式
                    use_cuda
                        ? "CUDA Path Tracing"
                        : debug_mode_names[debug_mode],

                    // 实际帧缓冲分辨率
                    current_fb_width,
                    current_fb_height,

                    // 平均 FPS 和帧耗时
                    stats.fps(),
                    stats.frame_time_ms(),

                    // 场景几何复杂度
                    draw_stats.triangles,
                    draw_stats.draw_calls,

                    // 后处理状态
                    exposure_ev,
                    tone_mapping_enabled ? "ON" : "OFF",

                    // 垂直同步设置
                    vsync_enabled ? "ON" : "OFF"
                );
            }
            // 更新 GLFW 窗口标题
            glfwSetWindowTitle(window, title);
        }
    }
    return exit_code;
}