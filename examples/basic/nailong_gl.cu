// OpenGL
#include <GL/glew.h>
#include <GLFW/glfw3.h>

// 输入、数学库、相机
#include "../../src/core/input.hpp"
#include "../../src/core/math3d.hpp"
#include "../../src/core/orbit_camera.hpp"
#include "../../src/core/frame_stats.hpp"
#include "../../src/scene/scene.hpp"
#include "../../src/editor/object_controls.hpp"

#include "../../src/platform/gl_window.hpp"
#include "../../src/rendering/rasterizer/raster_renderer.hpp"
#include "../../src/rendering/display/path_trace_session.cuh"
#include "../../src/rendering/display/post_process_pass.hpp"

#include "../../src/loading/mesh_converter.cuh"
#include "../../src/core/app_state.hpp"
#include "../../src/profiling/profile_report.hpp"

#include <cstdio>
#include <fstream>
#include <algorithm>
#include <vector>
#include <string>
#include <cmath>

// 窗口标题区分显示帧率和 CUDA 实际分辨率。
static void update_title(GLFWwindow* window, const app_state& state, const frame_stats& stats,
                         const raster_stats& draw_stats, const gl_image_texture& cuda_image,
                         int current_fb_width, int current_fb_height, const scene_object* selected) {
    char title[512] = {};

    // CUDA 模式显示路径追踪参数
    if (state.use_cuda()) {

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
            state.cuda_settings.spp,
            state.cuda_settings.max_depth,

            // 根据实际输出宽度计算缩放比例
            100.0 * cuda_image.width() / current_fb_width,

            stats.fps(),
            state.exposure_ev,

            state.tone_mapping_enabled ? "ON" : "OFF"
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
            state.debug_name(),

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
            state.exposure_ev,
            state.tone_mapping_enabled ? "ON" : "OFF",

            // 垂直同步设置
            state.vsync_enabled ? "ON" : "OFF"
        );
    }
    // 更新 GLFW 窗口标题
    std::string caption = "Selected: ";
    caption += selected ? selected->name : "None";
    if (selected && !selected->visible) caption += " (hidden)";
    if (selected && selected->is_light()) {
        char info[80];
        std::snprintf(info, sizeof(info), " | Le %.2f | Y %.2f", selected->light().intensity,
                      selected->world_position().y);
        caption += info;
    }
    caption += " | ";
    caption += title;
    glfwSetWindowTitle(window, caption.c_str());
}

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

    return true;
}

// 创建奶龙示例中的基本几何体
// 场景配置保留在示例层
static void create_basic_objects(
    scene& world,
    float ground_y
){
    // ================= 灰色地面 =================

    {
        solid_properties ground;

        ground.type = solid_type::plane;

        ground.base_color = {
            0.45f, 0.48f, 0.52f
        };

        ground.roughness = 0.85f;
        ground.metallic = 0.0f;

        transform t;

        t.position = {
            0.0f, ground_y, 0.0f
        };

        t.scale = {
            8.0f, 1.0f, 8.0f
        };

        world.add_solid("Ground", ground, t);
    }

    // ================= 左侧银色金属球 =================

    {
        solid_properties sphere;

        sphere.type = solid_type::sphere;

        sphere.base_color = {
            0.72f, 0.82f, 0.95f
        };

        sphere.roughness = 0.30f;
        sphere.metallic = 1.0f;

        transform t;

        t.position = {
            -2.25f, -0.60f, 0.0f
        };

        t.scale = {
            0.45f, 0.45f, 0.45f
        };

        world.add_solid("Silver Sphere", sphere, t);
    }

    // ================= 前方绿色球 =================

    {
        solid_properties sphere;

        sphere.type = solid_type::sphere;

        sphere.base_color = {
            0.22f, 0.65f, 0.30f
        };

        sphere.roughness = 0.90f;
        sphere.metallic = 0.0f;

        transform t;

        t.position = {
            0.0f, -0.68f, 2.0f
        };

        t.scale = {
            0.37f, 0.37f, 0.37f
        };

        world.add_solid("Green Sphere", sphere, t);
    }

    // ================= 右侧红色光滑球 =================

    {
        solid_properties sphere;

        sphere.type = solid_type::sphere;

        sphere.base_color = {
            0.90f, 0.20f, 0.08f
        };

        sphere.roughness = 0.18f;
        sphere.metallic = 0.0f;

        transform t;

        t.position = {
            2.10f, -0.72f, 0.20f
        };

        t.scale = {
            0.33f, 0.33f, 0.33f
        };

        world.add_solid("Red Sphere", sphere, t);
    }
}

int main(int argc, char** argv) {
    const bool benchmark = argc == 2 && std::string(argv[1]) == "--benchmark";
    const bool smoke = argc == 2 && std::string(argv[1]) == "--smoke";
    if (argc != 1 && !benchmark && !smoke) {
        std::fprintf(stderr, "Usage: %s [--benchmark|--smoke]\n", argv[0]);
        return 2;
    }
    // input 必须比回调存活更久。先声明窗口，再声明 GL 资源，使窗口最后释放
    input app_input;
    gl_window context;
    std::string window_error;
    if (!context.open(1280, 720, "CUDA Hybrid Renderer", window_error, !smoke && !benchmark)) {
        std::fprintf(stderr, "%s\n", window_error.c_str());
        return 1;
    }
    GLFWwindow* window = context.get();
    app_input.attach(window);

    // ================= 光照参数 =================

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

    app_state state(initial_camera);
    // 自动测量与交互按 B 共用状态机。隐藏窗口仍需可用的 GL 上下文。
    std::ofstream samples;
    if (benchmark) {
        state.mode = render_mode::path_tracing;
        samples.open("results/cuda_samples.csv");
        if (!samples) return 1;
        samples << "width,height,spp,depth,kernel_ms,glfw_ms,steady_ms,d2h_ms,upload_ms,total_ms\n";
    }
    glfwSwapInterval(state.vsync_enabled ? 1 : 0);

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

    mesh_library resources;

    // 两个渲染后端共享的 CPU 模型数据
    obj_mesh_source source;
    obj_mesh_data converted;

    // 场景地面高度
    constexpr float ground_y = -1.05f;
    if (!load_gl_obj(
        obj_path,
        1.8f,
        0.0f, // 脚底作为局部原点，地面高度只在场景变换中应用一次。
        34.0f,
        source,
        converted
    )) {
        return 1;
    }

    // GL 资源随窗口存活，初始化时一次性加载着色器、材质及 uniform 位置。
    const std::string shader_dir = "../../assets/shaders";
    const mesh_id nailong_mesh_id = resources.add(std::move(converted), std::move(source.materials));
    if (!nailong_mesh_id) return 1;
    raster_renderer raster;
    post_process_pass post;
    if (!raster.initialize(shader_dir, ambient_color,
                           resources.materials()) ||
        !post.initialize(shader_dir)) {
        std::fprintf(stderr, "Failed to initialize rendering passes.\n");
        return 1;
    }
    // 只在加载时转换并上传，每个实例通过 mesh_id 复用 GPU 数据。
    for (size_t i = 0; i < resources.size(); ++i) {
        const auto id = static_cast<mesh_id>(i + 1);
        const auto& resource = *resources.find(id);
        std::vector<gl_vertex> vertices;
        std::vector<unsigned int> indices;
        convert_to_gl_mesh_data(resource.geometry, vertices, indices);
        if (!raster.upload_mesh(id, vertices, indices, resource.triangle_material_ids)) {
            std::fprintf(stderr, "Mesh upload failed.\n");
            return 1;
        }
    }
    int exit_code = 0;

    scene world;

    // 添加地面与三个球体
    create_basic_objects(world, ground_y);

    transform nailong_transform;
    nailong_transform.position = {0.0f, ground_y, 0.0f};
    const object_id nailong_id = world.add_mesh("Nailong", nailong_mesh_id, nailong_transform);
    if (nailong_id == invalid_object_id) return 1;

    // 第二个实例独立落地，主模型的键盘控制不影响它。
    transform companion;
    companion.position = {1.05f, ground_y, -0.65f};
    companion.rotation.y = math3d::radians(-25.0f);
    companion.scale = {0.60f, 0.60f, 0.60f};
    const auto companion_id = world.add_mesh("Nailong Mini", nailong_mesh_id, companion);
    if (!companion_id) return 1;

    // 保留原 CUDA 场景的白色球灯参数，两个后端从同一个对象取值。
    transform lamp;
    lamp.position = {0.0f, 3.0f, 0.0f};
    const auto lamp_id = world.add_light("Main Light", light_properties{}, lamp);
    if (!lamp_id) return 1;

    object_controls editor(world, nailong_id);
    bool refresh_title = true;

    // 首次构建场景树，更新世界矩阵与法线矩阵
    if (!world.update_world_transforms()) {

        std::fprintf(
            stderr,
            "Failed to update scene transforms.\n"
        );

        return 1;
    }

    // 输出场景初始化统计
    const auto& transform_stats =
        world.last_update_stats();

    std::printf(
        "Scene initialized: %zu objects\n",
        world.size()
    );

    std::printf(
        "World matrices computed: %zu\n",
        transform_stats.world_recomputed
    );

    std::printf(
        "Normal matrices computed: %zu\n",
        transform_stats.normal_recomputed
    );

    path_trace_session tracer(
        resources,
        world.objects()
    );
    const auto& cuda_image = tracer.image();
    double last_time = glfwGetTime();
    frame_stats stats(last_time);

    // 状态层恢复用户参数，窗口层同步实际交换间隔，丢弃测试帧和异常帧的计时。
    auto resume_display = [&]() {
        glfwSwapInterval(state.vsync_enabled ? 1 : 0);
        tracer.invalidate_image();
        last_time = glfwGetTime();
        stats.reset(last_time);
    };

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        input_frame frame = app_input.consume_frame();
        if (benchmark && !state.benchmarking()) frame.keys_pressed[to_index(key_code::B)] = true;
        int width = 0, height = 0, window_height = 0;
        glfwGetFramebufferSize(window, &width, &height);
        glfwGetWindowSize(window, nullptr, &window_height);
        if ((benchmark || smoke) && (width <= 0 || height <= 0)) return 1;
        const double now = glfwGetTime();
        const float dt = static_cast<float>(std::min(now - last_time, 0.1));
        last_time = now;

        const auto old_mode = state.mode;
        const bool old_vsync = state.vsync_enabled;
        const auto action = state.update(frame, dt, fov_y, window_height, width, height);
        if (action == frame_action::quit) {
            glfwSwapInterval(state.vsync_enabled ? 1 : 0);
            break;
        }
        if (action == frame_action::cancelled) {
            if (benchmark) return 1;
            resume_display();
            continue;
        }
        if (old_vsync != state.vsync_enabled) {
            glfwSwapInterval(state.vsync_enabled ? 1 : 0);
            stats.reset(now);
        }
        if (old_mode != state.mode) {
            glfwSetWindowTitle(window, state.mode_name());
            stats.reset(now);
        }
        if (width <= 0 || height <= 0) {
            glfwWaitEventsTimeout(0.1);
            last_time = glfwGetTime();
            stats.reset(last_time);
            continue;
        }

        const bool use_cuda = state.use_cuda();
        // 计时期间冻结编辑，避免场景变化影响性能样本。
        if (!state.benchmarking() && !benchmark && !smoke) {
            editor.update(world, frame, dt);
            refresh_title = refresh_title || old_mode != state.mode ||
                frame.was_key_pressed(key_code::TAB) || frame.was_key_pressed(key_code::H) ||
                frame.was_key_pressed(key_code::R) || frame.was_key_pressed(key_code::LEFT_BRACKET) ||
                frame.was_key_pressed(key_code::RIGHT_BRACKET);
        }
        // 更新当前场景的变换
        // 场景静止时通过 Dirty Flag 直接返回
        if (!world.update_world_transforms()) {

            std::fprintf(
                stderr,
                "Scene transform update failed.\n"
            );

            return 1;
        }
        const auto& cam = state.cam;
        world_sphere_light light;
        if (!world.world_light(light)) {
            std::fprintf(stderr, "Invalid sphere light. Check uniform scaling and finite parameters.\n");
            return 1;
        }
        raster_stats draw_stats{};
        path_trace_profile profile{};
        if (!use_cuda) {
            // 仅光栅化需要 View 和 Projection，路径追踪直接使用世界空间相机。
            const float aspect = static_cast<float>(width) / height;
            const auto projection = math3d::perspective(fov_y, aspect, 0.1f, 100.0f);
            const raster_frame frame_data{width, height, cam.view_matrix(), projection,
                                          cam.position(), state.debug_mode, light};
            if (!raster.draw(frame_data, world.objects(), draw_stats)) {
                std::fprintf(stderr, "Raster render failed at %d x %d.\n", width, height);
                exit_code = 1;
                break;
            }
        }
        else {
            const trace_request request{
                cam.position(),
                cam.target(),
                fov_degrees,
                width,
                height,
                state.cuda_settings,
                world.revision()
            };
            std::string error;
            auto* timing = action == frame_action::profile ? &profile : nullptr;
            if (!tracer.update(request, light, timing, error)) {
                std::fprintf(stderr, "CUDA rendering failed: %s\n", error.c_str());
                if (benchmark || smoke) return 1;
                state.cuda_failed();
                resume_display();
                glfwSetWindowTitle(window, state.mode_name());
                continue;
            }
        }

        const GLuint texture = use_cuda ? cuda_image.id() : raster.color_texture();
        post.draw(texture, {0, 0, width, height},
                  {state.exposure_ev, state.tone_mapping_enabled, use_cuda, use_cuda ? 0 : state.debug_mode});
        ++draw_stats.draw_calls;
        if ((benchmark || smoke) && glGetError() != GL_NO_ERROR) return 1;
        glfwSwapBuffers(window);
        if (smoke) {
            // 两个后端先画双实例，再隐藏小模型重画，检查 CUDA 版本失效。
            const bool both = world.find(companion_id)->visible;
            const size_t instances = both ? 2 : 1;
            const bool lit = world.find(lamp_id)->visible;
            if (!use_cuda && (draw_stats.mesh_instances != instances || draw_stats.light_drawn != lit)) return 1;
            if (use_cuda) {
                // 地面两个三角形、三个球，另加可选的发光球。
                const size_t triangles = resources.find(nailong_mesh_id)->geometry.triangle_count();
                if (tracer.shape_count() != instances * triangles + 5 + lit) return 1;
                if (!lit) return 0;
                const auto target = both ? companion_id : lamp_id;
                // 模拟用户切到下一实例，单纯选中不应让 CUDA 缓存失效。
                const auto revision = world.revision();
                input_frame pick{};
                pick.keys_pressed[to_index(key_code::TAB)] = true;
                editor.update(world, pick, dt);
                if (editor.selected().selected_id() != target || world.revision() != revision) return 1;
                input_frame hide{};
                hide.keys_pressed[to_index(key_code::H)] = true;
                editor.update(world, hide, dt);
                if (world.find(target)->visible || world.revision() != revision + 1) return 1;
                state.mode = render_mode::rasterization;
                continue;
            }
            state.mode = render_mode::path_tracing;
            continue;
        }

        // 端到端时间包含缓冲交换，只有自动测试才累积样本。
        if (action == frame_action::profile) {
            profile.total_ms = (glfwGetTime() - tracer.profile_start()) * 1000.0;
            if (state.benchmarking()) {
                // 交换缓冲并结束计时后记录原始样本，包含各组预热帧。
                if (benchmark) {
                    samples << cuda_image.width() << ',' << cuda_image.height() << ','
                            << state.cuda_settings.spp << ',' << state.cuda_settings.max_depth << ','
                            << profile.kernel_ms << ',' << profile.render_cpu_ms << ',' << profile.steady_ms
                            << ',' << profile.download_ms << ',' << profile.upload_ms << ',' << profile.total_ms << '\n';
                }
                if (state.submit_sample(profile, cuda_image.width(), cuda_image.height())) {
                    if (benchmark) {
                        samples.close();
                        return samples ? 0 : 1;
                    }
                    resume_display();
                }
                continue;
            }
            print_profile(profile, state.cuda_settings, cuda_image.width(), cuda_image.height(),
                          state.vsync_enabled);
        }
        if (stats.update(glfwGetTime()) || refresh_title) {
            update_title(window, state, stats, draw_stats, cuda_image, width, height,
                         editor.selected().selected_object(world));
            refresh_title = false;
        }
    }
    return (benchmark || smoke) ? 1 : exit_code;
}
