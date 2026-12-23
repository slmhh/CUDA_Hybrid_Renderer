// OpenGL
#include <GL/glew.h>
#include <GLFW/glfw3.h>

// 输入、数学库、相机
#include "../../src/core/input.hpp"
#include "../../src/core/math3d.hpp"
#include "../../src/core/orbit_camera.hpp"
#include "../../src/core/frame_stats.hpp"

// OpenGL Mesh
#include "../../src/rendering/rasterizer/gl_mesh.hpp"
#include "../../src/rendering/rasterizer/gl_hdr_framebuffer.hpp"
#include "../../src/rendering/rasterizer/gl_primitives.hpp"
#include "../../src/rendering/rasterizer/gl_image_texture.hpp"
#include "../../src/rendering/rasterizer/gl_shader.hpp"
#include "../../src/rendering/rasterizer/gl_post_process.hpp"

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

enum class solid_type{
    plane,
    sphere
};

struct solid_object{
    solid_type type;

    math3d::vec3 position;  // 世界空间位置
    math3d::vec3 scale;     // 缩放比例

    math3d::vec3 base_color; // 线性RGB 基础颜色
    float roughness;        // 粗糙度
    float metallic;         // 金属度
};


// 将已有的 CPU Mesh 转换为 OpenGL 所需的顶点和索引格式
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

// OpenGL 纹理的用途
enum class gl_texture_type {
    BASE_COLOR,   // 基础颜色，需要 sRGB 解码
    ROUGHNESS,    // 粗糙度，线性标量
    METALLIC      // 金属度，线性标量
};

// 使用与 CUDA 相同的顶行优先像素。只在着色器中翻转 V，避免修改全局解码状态。
static GLuint upload_gl_texture(const image_data& image, gl_texture_type type) {
    if (!image.valid()) return 0;
    const int width = image.width;
    const int height = image.height;
    const auto* pixels = image.pixels.data();
    GLuint texture = 0;

    // 创建纹理对象
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);

    // 根据纹理用途决定 GPU 内部存储格式
    const GLint internal_format =
        type == gl_texture_type::BASE_COLOR
            ? GL_SRGB8_ALPHA8
            : GL_R8;

    // 上传图片数据
    glTexImage2D(
        GL_TEXTURE_2D,
        0,
        internal_format,
        width,
        height,
        0,
        GL_RGBA,
        GL_UNSIGNED_BYTE,
        pixels
    );

    // 自动生成多级渐远纹理
    glGenerateMipmap(GL_TEXTURE_2D);

    // 纹理缩小时使用三线性过滤
    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MIN_FILTER,
        GL_LINEAR_MIPMAP_LINEAR
    );

    // 纹理放大时使用双线性过滤
    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MAG_FILTER,
        GL_LINEAR
    );

    // 限制纹理边界采样
    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_WRAP_S,
        GL_CLAMP_TO_EDGE
    );

    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_WRAP_T,
        GL_CLAMP_TO_EDGE
    );

    glBindTexture(GL_TEXTURE_2D, 0);

    if (glGetError() != GL_NO_ERROR) {
        glDeleteTextures(1, &texture);
        return 0;
    }
    return texture;
}

static void on_framebuffer_resize(
    GLFWwindow*,
    int width,
    int height
) {
    glViewport(0, 0, width, height);
}

int main() {
    if (!glfwInit()) {
        std::fprintf(stderr, "Failed to initialize GLFW.\n");
        return 1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(
        1280,
        720,
        "CUDA Hybrid Renderer",
        nullptr,
        nullptr
    );

    if (window == nullptr) {
        std::fprintf(stderr, "Failed to create GLFW window.\n");
        glfwTerminate();
        return 1;
    }

    glfwMakeContextCurrent(window);

    input app_input;
    app_input.attach(window);

    glewExperimental = GL_TRUE;
    const GLenum glew_status = glewInit();

    if (glew_status != GLEW_OK) {
        std::fprintf(
            stderr,
            "Failed to initialize GLEW: %s\n",
            glewGetErrorString(glew_status)
        );
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    // 默认启用垂直同步
    bool vsync_enabled = true;

    glfwSwapInterval(vsync_enabled ? 1 : 0);
    glfwSetFramebufferSizeCallback(window, on_framebuffer_resize);

    int framebuffer_width = 0;
    int framebuffer_height = 0;
    glfwGetFramebufferSize(window, &framebuffer_width, &framebuffer_height);
    glViewport(0, 0, framebuffer_width, framebuffer_height);

    // 为后续 3D 几何和遮挡关系启用深度测试。
    glEnable(GL_DEPTH_TEST);

    // 开启面剔除
    glEnable(GL_CULL_FACE);

    // 剔除背向摄像机的三角形
    glCullFace(GL_BACK);

    // 将逆时针排列的三角形定义为正面
    glFrontFace(GL_CCW);

    // 顶点着色器：把世界坐标先变换到视图空间，再投影到裁剪空间。
    // UV 原样传给片段着色器。
    const char* vertex_shader_source = R"(
    #version 330 core

    // 顶点属性
    layout (location = 0) in vec3 in_position;
    layout (location = 1) in vec2 in_uv;
    layout (location = 2) in vec3 in_normal;

    // MVP 矩阵
    uniform mat4 u_model;
    uniform mat4 u_view;
    uniform mat4 u_projection;

    // 输出给片段着色器
    out vec2 v_uv;
    out vec3 v_world_normal;
    out vec3 v_world_position;

    void main() {
        // 局部坐标 -> 世界坐标
        vec4 world_position = u_model * vec4(in_position, 1.0);

        v_world_position = world_position.xyz;

        // 世界坐标 -> 裁剪坐标
        gl_Position =
            u_projection * u_view * world_position;

        // 计算法线矩阵，正确处理非均匀缩放
        mat3 normal_matrix =
            transpose(inverse(mat3(u_model)));

        // 将法线变换到世界空间
        v_world_normal =
            normalize(normal_matrix * in_normal);

        // 传递纹理坐标
        v_uv = in_uv;
    }
    )";

    // 片段着色器：用插值后的 UV 从 2D 纹理采样。
    const char* fragment_shader_source = R"(
    #version 330 core

    // 从顶点着色器接收插值后的属性
    in vec2 v_uv;
    in vec3 v_world_normal;
    in vec3 v_world_position;

    out vec4 out_color;

    // ================= PBR 材质纹理 =================

    // 基础颜色
    uniform sampler2D u_base_color_texture;

    // 粗糙度
    uniform sampler2D u_roughness_texture;

    // 金属度
    uniform sampler2D u_metallic_texture;

    // 三个位分别表示颜色、粗糙度和金属度贴图存在。
    uniform int u_texture_mask;

    // 无贴图物体使用的线性基础颜色
    uniform vec3 u_base_color;

    // 无贴图物体的粗糙度
    uniform float u_roughness;

    // 无贴图物体的金属度
    uniform float u_metallic;

    // 材质调试显示模式
    // 0：正常光照
    // 1：基础颜色
    // 2：粗糙度
    // 3：金属度
    uniform int u_debug_mode;

    // 从物体表面指向光源的世界空间方向
    uniform vec3 u_light_direction;

    // 方向光颜色及强度
    uniform vec3 u_light_color;

    // 环境光颜色及强度
    uniform vec3 u_ambient_color;

    // 摄像机的世界空间位置
    uniform vec3 u_camera_position;

    // 圆周率，用于 BRDF 归一化
    const float PI = 3.14159265358979323846;

    // GGX 法线分布函数（Normal Distribution Function）
    // 描述微表面法线在半程向量 H 附近的分布密度
    float ggx_distribution(
        float NdotH,
        float roughness
    ) {
        // 将感知粗糙度转换为 GGX 分布参数
        float alpha = roughness * roughness;

        // GGX 公式使用 alpha 的平方
        float alpha_squared = alpha * alpha;

        // 法线与半程向量夹角余弦的平方
        float NdotH_squared = NdotH * NdotH;

        // GGX 分母中的括号部分
        float denominator =
            NdotH_squared * (alpha_squared - 1.0)
            + 1.0;

        return alpha_squared /
            (PI * denominator * denominator);
    }

    // Schlick 菲涅尔近似
    // 根据观察方向和微表面法线之间的夹角计算反射率
    vec3 fresnel_schlick(
        float VdotH,
        vec3 F0
    ) {
        // 防止浮点误差导致余弦值超出范围
        float cosine = clamp(VdotH, 0.0, 1.0);

        // 菲涅尔角度因子
        float factor = pow(
            1.0 - cosine,
            5.0
        );

        // 在基础反射率 F0 和完全反射之间插值
        return F0 + (vec3(1.0) - F0) * factor;
    }

    // GGX-Smith 单方向几何可见性函数
    // NdotDirection 可以是 NdotV 或 NdotL
    float ggx_smith_g1(
        float NdotDirection,
        float roughness
    ) {
        float alpha = roughness * roughness;
        float alpha_squared = alpha * alpha;

        float direction_squared =
            NdotDirection * NdotDirection;

        // 计算公式中的平方根部分
        float root = sqrt(
            alpha_squared
            + (1.0 - alpha_squared)
            * direction_squared
        );

        float denominator =
            NdotDirection + root;

        return (2.0 * NdotDirection)
            / denominator;
    }

    // Smith 几何遮蔽函数
    // 同时考虑入射光方向和观察方向的微表面遮挡
    float ggx_geometry_smith(
        float NdotV,
        float NdotL,
        float roughness
    ) {
        // 摄像机方向的可见性
        float G_view =
            ggx_smith_g1(NdotV, roughness);

        // 光源方向的可见性
        float G_light =
            ggx_smith_g1(NdotL, roughness);

        return G_view * G_light;
    }

 // Cook-Torrance 微表面 BRDF
    // 输入方向均为世界空间中的单位向量
    vec3 cook_torrance_brdf(
        vec3 N,
        vec3 V,
        vec3 L,
        vec3 base_color,
        float metallic,
        float roughness
    ) {
        // 法线与观察方向的夹角余弦
        float NdotV = clamp(dot(N, V), 0.0, 1.0);

        // 法线与光源方向的夹角余弦
        float NdotL = clamp(dot(N, L), 0.0, 1.0);

        // 光源或摄像机位于表面背面时，没有直接反射贡献
        if (NdotV <= 0.0 || NdotL <= 0.0) {
            return vec3(0.0);
        }

        // 防止两个方向接近完全相反时归一化零向量
        vec3 half_sum = V + L;

        if (dot(half_sum, half_sum) < 1e-10) {
            return vec3(0.0);
        }

        // 半程向量
        vec3 H = normalize(half_sum);

        float NdotH = clamp(dot(N, H), 0.0, 1.0);
        float VdotH = clamp(dot(V, H), 0.0, 1.0);

        // 将材质参数限制在有效范围内
        metallic = clamp(metallic, 0.0, 1.0);
        roughness = clamp(roughness, 0.04, 1.0);

        // ================= 基础反射率 =================

        // 非金属使用默认的 4% 反射率
        // 金属使用基础颜色作为反射率
        vec3 F0 = mix(
            vec3(0.04),
            base_color,
            metallic
        );

        // ================= 微表面模型 =================

        // D：GGX 法线分布函数
        float D = ggx_distribution(
            NdotH,
            roughness
        );

        // F：Schlick 菲涅尔反射
        vec3 F = fresnel_schlick(
            VdotH,
            F0
        );

        // G：Smith 几何遮蔽
        float G = ggx_geometry_smith(
            NdotV,
            NdotL,
            roughness
        );

        // ================= 镜面反射 =================

        float denominator =
            4.0 * NdotV * NdotL;

        vec3 specular =
            (D * G * F) / denominator;

        // ================= 漫反射 =================

        // 剩余可参与漫反射的能量比例
        vec3 kD =
            (vec3(1.0) - F)
            * (1.0 - metallic);

        vec3 diffuse =
            kD * base_color / PI;

        // 返回完整 BRDF
        return diffuse + specular;
    }

    void main() {
        // ================= 获取材质属性 =================
        // 每个通道独立回退，允许同一模型混用纯色和部分贴图材质。
        vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
        vec3 base_color = (u_texture_mask & 1) != 0
            ? texture(u_base_color_texture, uv).rgb : u_base_color;
        float roughness = (u_texture_mask & 2) != 0
            ? texture(u_roughness_texture, uv).r : u_roughness;
        float metallic = (u_texture_mask & 4) != 0
            ? texture(u_metallic_texture, uv).r : u_metallic;

        // ================= 材质调试视图 =================

        // 保留线性基础颜色，交给后处理阶段编码
        if (u_debug_mode == 1) {
            out_color = vec4(base_color, 1.0);
            return;
        }

        // 模式 2：将粗糙度映射为灰度
        if (u_debug_mode == 2) {
            out_color = vec4(
                vec3(roughness),
                1.0
            );
            return;
        }

        // 模式 3：将金属度映射为灰度
        if (u_debug_mode == 3) {
            out_color = vec4(
                vec3(metallic),
                1.0
            );
            return;
        }

        // 测试
        // roughness = 0.3;
        // metallic = 1.0;

        // N：表面单位法线
        vec3 N = normalize(v_world_normal);

        // L：表面指向光源的单位方向
        vec3 L = normalize(u_light_direction);

        // V：表面指向摄像机的单位方向
        vec3 V = normalize(
            u_camera_position - v_world_position
        );

        // ================= Cook-Torrance PBR =================
        // 当前片段的 BRDF
        vec3 brdf = cook_torrance_brdf(
            N,
            V,
            L,
            base_color,
            metallic,
            roughness
        );

        // 光源方向与表面法线之间的夹角余弦
        float NdotL = max(dot(N, L), 0.0);

        // ================= 直接光照 =================

        // BRDF × 入射光强度 × 投影余弦
        vec3 direct_light =
            brdf * u_light_color * NdotL;

        // ================= 环境光 =================

        // 暂时使用常量环境光近似间接漫反射
        // 金属材质的漫反射贡献较少
        vec3 ambient =
            base_color
            * u_ambient_color
            * (1.0 - metallic);

        // ================= 光照合成 =================

        vec3 final_color =
            ambient + direct_light;

        // 将完整的线性 HDR 光照结果写入浮点纹理, 保留大于 1.0 的颜色值
        out_color = vec4(final_color, 1.0);
    }
    )";



    // 创建场景 PBR 光照程序
    const GLuint shader_program =
        create_shader_program(
            vertex_shader_source,
            fragment_shader_source
        );

    if (shader_program == 0) {
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    // ================= 设置纹理采样器 =================
    glUseProgram(shader_program);

    // 基础颜色使用纹理单元 0
    glUniform1i(
        glGetUniformLocation(
            shader_program,
            "u_base_color_texture"
        ),
        0
    );

    // 粗糙度使用纹理单元 1
    glUniform1i(
        glGetUniformLocation(
            shader_program,
            "u_roughness_texture"
        ),
        1
    );

    // 金属度使用纹理单元 2
    glUniform1i(
        glGetUniformLocation(
            shader_program,
            "u_metallic_texture"
        ),
        2
    );

    // 获取调试模式 uniform 的位置
    const GLint debug_mode_location =
        glGetUniformLocation(
            shader_program,
            "u_debug_mode"
        );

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

    // 获取光照 uniform 的位置
    const GLint light_direction_location =
        glGetUniformLocation(
            shader_program,
            "u_light_direction"
        );

    const GLint light_color_location =
        glGetUniformLocation(
            shader_program,
            "u_light_color"
        );

    const GLint ambient_color_location =
        glGetUniformLocation(
            shader_program,
            "u_ambient_color"
        );

    // 摄像机位置
    const GLint camera_position_location =
        glGetUniformLocation(
            shader_program,
            "u_camera_position"
        );

    // 上传方向光方向
    glUniform3f(
        light_direction_location,
        light_direction.x,
        light_direction.y,
        light_direction.z
    );

    // 上传方向光颜色
    glUniform3f(
        light_color_location,
        light_color.x,
        light_color.y,
        light_color.z
    );

    // 上传环境光颜色
    glUniform3f(
        ambient_color_location,
        ambient_color.x,
        ambient_color.y,
        ambient_color.z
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

    // 获取模型矩阵在着色器中的 uniform 位置
    const GLint model_location = glGetUniformLocation(shader_program, "u_model");

    // ================= 材质参数位置 =================
    const GLint texture_mask_location =
        glGetUniformLocation(
            shader_program,
            "u_texture_mask"
        );

    const GLint base_color_location =
        glGetUniformLocation(
            shader_program,
            "u_base_color"
        );

    const GLint roughness_location =
        glGetUniformLocation(
            shader_program,
            "u_roughness"
        );

    const GLint metallic_location =
        glGetUniformLocation(
            shader_program,
            "u_metallic"
        );

    const GLint view_location =
        glGetUniformLocation(shader_program, "u_view");

    const GLint projection_location =
        glGetUniformLocation(shader_program, "u_projection");

    if (view_location < 0 || projection_location < 0 || model_location < 0) {
        std::fprintf(stderr, "Failed to find matrix uniforms.\n");
        glDeleteProgram(shader_program);
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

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
        glDeleteProgram(shader_program);
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    // ================= 加载 PBR 材质纹理 =================
    // 每个 MTL 材质占三个槽位，最后一组留给没有 usemtl 的面。
    const obj_material fallback;
    std::vector<GLuint> textures((source.materials.size() + 1) * 3, 0);
    auto release_textures = [&]() {
        glDeleteTextures(static_cast<GLsizei>(textures.size()), textures.data());
    };
    bool uploaded = true;
    for (size_t i = 0; i < source.materials.size() && uploaded; ++i) {
        const auto& mat = source.materials[i];
        auto upload = [&](int slot, const auto& image, gl_texture_type type) {
            if (!image) return true;
            auto& id = textures[3 * i + slot];
            id = upload_gl_texture(*image, type);
            return id != 0;
        };
        uploaded = upload(0, mat.base_image, gl_texture_type::BASE_COLOR) &&
                   upload(1, mat.roughness_image, gl_texture_type::ROUGHNESS) &&
                   upload(2, mat.metallic_image, gl_texture_type::METALLIC);
    }
    if (!uploaded) {
        std::fprintf(stderr, "Failed to upload OBJ textures.\n");
        release_textures();
        glDeleteProgram(shader_program);

        glfwDestroyWindow(window);
        glfwTerminate();

        return 1;
    }

    // 只合并连续且材质相同的三角形，保持 CUDA 和 OpenGL 的面顺序一致。
    struct material_range { size_t first, count, slot; };
    std::vector<material_range> ranges;
    for (size_t face = 0; face < converted.triangle_material_ids.size(); ++face) {
        const int id = converted.triangle_material_ids[face];
        const auto slot = id >= 0 && static_cast<size_t>(id) < source.materials.size()
            ? static_cast<size_t>(id) : source.materials.size();
        if (ranges.empty() || ranges.back().slot != slot) ranges.push_back({3 * face, 0, slot});
        ranges.back().count += 3;
    }

    // 创建后处理着色器程序
    const GLuint post_program =
        create_shader_program(
            post_vertex_shader_source,
            post_fragment_shader_source
        );

    if (post_program == 0) {
        release_textures();
        glDeleteProgram(shader_program);

        glfwDestroyWindow(window);
        glfwTerminate();

        return 1;
    }

    // 激活后处理程序
    glUseProgram(post_program);

    // 不同渲染后端使用不同的图像原点
    const GLint flip_y_location =
        glGetUniformLocation(
            post_program,
            "u_flip_y"
        );

    // HDR 颜色纹理使用纹理单元 0
    glUniform1i(
        glGetUniformLocation(
            post_program,
            "u_hdr_texture"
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

    // 后处理阶段也需要知道当前调试模式
    const GLint post_debug_mode_location =
        glGetUniformLocation(
            post_program,
            "u_debug_mode"
        );

    int exit_code = 0;
    // 限制 OpenGL Mesh 的生命周期
{
    // HDR 离屏渲染目标
    gl_hdr_framebuffer hdr_buffer;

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

    // 全屏三角形需要一个有效的 VAO
    // 顶点位置由 gl_VertexID 生成，无需 VBO
    GLuint fullscreen_vao = 0;
    glGenVertexArrays(1, &fullscreen_vao);

    // 初始曝光补偿为 0 档，亮度倍率为 1
    float exposure_ev = 0.0f;

    // 默认开启 Reinhard 色调映射
    bool tone_mapping_enabled = true;

    // 创建奶龙模型的 OpenGL GPU 资源
    gl_mesh nailong(
        vertices.data(),
        vertices.size(),
        indices.data(),
        indices.size()
    );

    // 创建地面 Mesh
    gl_mesh ground = make_gl_plane();

    // 创建单位球 Mesh
    // 后续三个不同材质的球共用这一份几何数据
    gl_mesh sphere = make_gl_uv_sphere();

    // OpenGL 和 CUDA 共用的场景物体参数
    const solid_object solid_objects[] = {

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

    // 当前帧提交的场景三角形数量
    size_t scene_triangle_count = 0;

    // 当前帧 OpenGL 绘制调用次数
    unsigned int draw_call_count = 0;

    // 统一执行场景 Mesh 绘制和统计
    auto draw_scene_mesh = [&](const gl_mesh& geometry) {

        geometry.draw();

        // 统计本次绘制提交的三角形
        scene_triangle_count += geometry.triangle_count();

        // 统计一次 Draw Call
        ++draw_call_count;
    };

    // 绘制使用固定 PBR 材质参数的物体
    // 调用前需要确保当前激活的是场景 PBR Shader
    auto draw_solid_object = [&](
        const gl_mesh& geometry,
        const math3d::vec3& position,
        const math3d::vec3& scale,
        const math3d::vec3& base_color,
        float roughness,
        float metallic
    ) {
        // 构建物体独立的模型矩阵
        const math3d::mat4 object_model =
            math3d::translate(position)
            * math3d::scale(scale);

        // 上传当前物体的模型矩阵
        glUniformMatrix4fv(
            model_location,
            1,
            GL_FALSE,
            &object_model.m[0][0]
        );

        // 当前物体使用固定材质参数
        glUniform1i(
            texture_mask_location,
            GL_FALSE
        );

        // 上传基础颜色，输入值为线性 RGB
        glUniform3f(
            base_color_location,
            base_color.x,
            base_color.y,
            base_color.z
        );

        // 上传粗糙度
        glUniform1f(
            roughness_location,
            roughness
        );

        // 上传金属度
        glUniform1f(
            metallic_location,
            metallic
        );

        // 执行绘制并统计三角形和 Draw Call
        draw_scene_mesh(geometry);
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

        // 只有光栅化模式需要 OpenGL HDR Framebuffer
        if (!use_cuda &&
            !hdr_buffer.resize(
                current_fb_width,
                current_fb_height
            )) {
            
            std::fprintf(
                stderr,
                "Failed to resize HDR framebuffer to %d x %d.\n",
                current_fb_width,
                current_fb_height
            );

            exit_code = 1;
            break;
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

        // 每帧重新统计，避免跨帧累加
        scene_triangle_count = 0;
        draw_call_count = 0;

        // ================= OpenGL 光栅化 =================
        if (!use_cuda) {

            hdr_buffer.bind();

        // 三维模型绘制需要深度测试和背面剔除
        glEnable(GL_DEPTH_TEST);
        glEnable(GL_CULL_FACE);

        // alpha=0 标记没有模型覆盖的背景像素
        glClearColor(0.0f, 0.0f, 0.0f, 0.0f);

        glClear(
            GL_COLOR_BUFFER_BIT |
            GL_DEPTH_BUFFER_BIT
        );

        // 使用 PBR 光照程序
        glUseProgram(shader_program);

        // 上传当前显示模式
        glUniform1i(
            debug_mode_location,
            debug_mode
        );

        // 获取当前帧摄像机的世界空间位置
        const math3d::vec3 camera_position = cam.position();

        // 上传摄像机位置，用于计算镜面反射方向
        glUniform3f(
            camera_position_location,
            camera_position.x,
            camera_position.y,
            camera_position.z
        );

        // 将 CPU 计算出的模型矩阵上传到 GPU
        glUniformMatrix4fv(
            model_location,
            1,
            GL_FALSE,
            &model.m[0][0]
        );

        // math3d::mat4 是列主序，GL_FALSE 表示不转置。
        glUniformMatrix4fv(
            view_location,
            1,
            GL_FALSE,
            &view.m[0][0]
        );

        glUniformMatrix4fv(
            projection_location,
            1,
            GL_FALSE,
            &projection.m[0][0]
        );

        // 逐段绑定该材质拥有的贴图，并为缺失通道提供相同的 CPU 标量。
        for (const auto& range : ranges) {
            const auto& mat = range.slot < source.materials.size()
                ? source.materials[range.slot] : fallback;
            int mask = 0;
            for (int unit = 0; unit < 3; ++unit) {
                const auto texture = textures[range.slot * 3 + unit];
                glActiveTexture(GL_TEXTURE0 + unit);
                glBindTexture(GL_TEXTURE_2D, texture);
                if (texture) mask |= 1 << unit;
            }
            glUniform1i(texture_mask_location, mask);
            glUniform3fv(base_color_location, 1, mat.base_color.data());
            glUniform1f(roughness_location, mat.roughness);
            glUniform1f(metallic_location, mat.metallic);
            nailong.draw_range(range.first, range.count);
            scene_triangle_count += range.count / 3;
            ++draw_call_count;
        }
        glActiveTexture(GL_TEXTURE0);

        // 根据共享场景参数绘制地面和球体
        for (const solid_object& object : solid_objects) {

            // 根据类型选择 OpenGL Mesh
            const gl_mesh& geometry =
                object.type == solid_type::plane
                ? ground
                : sphere;

            draw_solid_object(
                geometry,
                object.position,
                object.scale,
                object.base_color,
                object.roughness,
                object.metallic
            );
        }
    } // OpenGL 光栅化结束
    // ================= CUDA 路径追踪 =================
    else {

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

        // 恢复窗口默认帧缓冲
        gl_hdr_framebuffer::unbind();

        // 恢复窗口视口
        glViewport(
            0,
            0,
            current_fb_width,
            current_fb_height
        );

        // 全屏后处理不需要深度测试与背面剔除
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);

        // 激活后处理程序
        glUseProgram(post_program);

        // 上传曝光补偿
        glUniform1f(
            exposure_location,
            exposure_ev
        );

        // 上传色调映射开关
        glUniform1i(
            tone_mapping_location,
            tone_mapping_enabled ? 1 : 0
        );

        // ================= 统一后处理 =================

        // CUDA 图像需要垂直翻转
        glUniform1i(
            flip_y_location,
            use_cuda ? GL_TRUE : GL_FALSE
        );

        // CUDA 当前只支持正常渲染视图
        glUniform1i(
            post_debug_mode_location,
            use_cuda ? 0 : debug_mode
        );

        // 根据渲染模式选择 HDR 纹理
        const GLuint display_texture =
            use_cuda
            ? cuda_image.id()
            : hdr_buffer.color_texture();

        // 将选中的纹理交给后处理 Shader
        glActiveTexture(GL_TEXTURE0);

        glBindTexture(
            GL_TEXTURE_2D,
            display_texture
        );

        // 绘制全屏三角形
        glBindVertexArray(fullscreen_vao);

        glDrawArrays(
            GL_TRIANGLES,
            0,
            3
        );

        // 全屏后处理也属于一次 Draw Call
        ++draw_call_count;

        glBindVertexArray(0);

        glBindTexture(GL_TEXTURE_2D, 0);

        // 将最终结果显示到窗口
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
                    scene_triangle_count,
                    draw_call_count,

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
    // 主循环结束，释放全屏三角形的 VAO
    glDeleteVertexArrays(1, &fullscreen_vao);

}
    // 释放材质纹理
    release_textures();

    // 释放两套着色器程序
    glDeleteProgram(post_program);
    glDeleteProgram(shader_program);

    glfwDestroyWindow(window);
    glfwTerminate();

    return exit_code;
}