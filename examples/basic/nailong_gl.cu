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

// 复用之前的 OBJ 加载器
#include "../../src/gpu/cuda/useful.cuh"
#include "../../src/loading/obj_mesh_loader.cuh"

// 图片解码
#define STB_IMAGE_IMPLEMENTATION
#include "../../third_party/stb_image.h"

#include <cstdio>
#include <algorithm>
#include <vector>
#include <string>
#include <cmath>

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
    std::vector<unsigned int>& indices
) {
    // 保存 tinyobjloader 解析后的原始数据
    obj_mesh_source source;

    std::string warning;
    std::string error;

    // 读取 OBJ 和 MTL
    const bool loaded = load_obj_source(
        obj_path,
        source,
        warning,
        error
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

    // 保存转换后的 CPU Mesh
    obj_mesh_data converted;

    // 复用原有的模型朝向调整、缩放、居中及法线处理
    if (!convert_obj_mesh(
            source,
            target_height,
            floor_height,
            yaw_degrees,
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

// 加载图片，并创建 OpenGL 2D 纹理
static GLuint load_gl_texture(const char* path,gl_texture_type type) {
    int width = 0;
    int height = 0;
    int channels = 0;

    // stb_image 默认从图片顶部开始读取
    // 将图片垂直翻转，使其与当前 OBJ UV 约定对应
    stbi_set_flip_vertically_on_load(1);

    // 强制解码为 RGBA 四通道
    unsigned char* pixels = stbi_load(
        path,
        &width,
        &height,
        &channels,
        4
    );

    // 恢复默认设置，避免影响后续图片加载
    stbi_set_flip_vertically_on_load(0);

    if (pixels == nullptr) {
        std::fprintf(
            stderr,
            "Texture load failed: %s\n",
            stbi_failure_reason()
        );

        return 0;
    }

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

    // OpenGL 已经复制了像素数据，释放 CPU 图片内存
    stbi_image_free(pixels);

    std::printf(
        "OpenGL Texture loaded: %d x %d\n",
        width,
        height
    );

    return texture;
}

static void on_framebuffer_resize(
    GLFWwindow*,
    int width,
    int height
) {
    glViewport(0, 0, width, height);
}

static GLuint compile_shader(GLenum type, const char* source) {
    const GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);

    GLint success = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);

    if (success == GL_FALSE) {
        char log[512] = {};
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        std::fprintf(stderr, "Shader compilation failed:\n%s\n", log);
        glDeleteShader(shader);
        return 0;
    }

    return shader;
}

// 编译并链接一组顶点着色器和片段着色器
static GLuint create_shader_program(
    const char* vertex_source,
    const char* fragment_source
) {
    const GLuint vertex_shader =
        compile_shader(GL_VERTEX_SHADER, vertex_source);

    const GLuint fragment_shader =
        compile_shader(GL_FRAGMENT_SHADER, fragment_source);

    if (vertex_shader == 0 || fragment_shader == 0) {
        if (vertex_shader != 0) {
            glDeleteShader(vertex_shader);
        }

        if (fragment_shader != 0) {
            glDeleteShader(fragment_shader);
        }

        return 0;
    }

    const GLuint program = glCreateProgram();

    glAttachShader(program, vertex_shader);
    glAttachShader(program, fragment_shader);

    glLinkProgram(program);

    GLint success = GL_FALSE;

    glGetProgramiv(
        program,
        GL_LINK_STATUS,
        &success
    );

    // 链接完成后，删除独立的着色器对象
    glDeleteShader(vertex_shader);
    glDeleteShader(fragment_shader);

    if (success == GL_FALSE) {
        char log[1024] = {};

        glGetProgramInfoLog(
            program,
            sizeof(log),
            nullptr,
            log
        );

        std::fprintf(
            stderr,
            "Shader linking failed:\n%s\n",
            log
        );

        glDeleteProgram(program);

        return 0;
    }

    return program;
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

    // 是否使用 PBR 材质贴图
    uniform bool u_use_textures;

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
        vec3 base_color;
        float roughness;
        float metallic;

        if (u_use_textures) {

            // 从 PBR 贴图中获取材质属性
            base_color =
                texture(u_base_color_texture, v_uv).rgb;

            roughness =
                texture(u_roughness_texture, v_uv).r;

            metallic =
                texture(u_metallic_texture, v_uv).r;
        }
        else {

            // 使用 CPU 上传的固定材质参数
            base_color = u_base_color;
            roughness = u_roughness;
            metallic = u_metallic;
        }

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

    // ================= 后处理顶点着色器 =================

    const char* post_vertex_shader_source = R"(
    #version 330 core

    out vec2 v_uv;

    void main() {
        // 使用顶点编号生成全屏三角形
        vec2 positions[3] = vec2[3](
            vec2(-1.0, -1.0),
            vec2( 3.0, -1.0),
            vec2(-1.0,  3.0)
        );

        vec2 position = positions[gl_VertexID];

        // NDC 坐标转换为纹理坐标
        v_uv = position * 0.5 + 0.5;

        gl_Position = vec4(position, 0.0, 1.0);
    }
    )";

    // ================= 后处理片段着色器 =================

    const char* post_fragment_shader_source = R"(
    #version 330 core

    in vec2 v_uv;

    out vec4 out_color;

    // 第一遍渲染生成的 HDR 纹理
    uniform sampler2D u_hdr_texture;

    // 曝光补偿，单位为档
    uniform float u_exposure_ev;

    // 是否启用 Tone Mapping
    uniform bool u_tone_mapping;

    // 当前材质调试模式
    uniform int u_debug_mode;

    // Reinhard 色调映射
    vec3 tone_map_reinhard(vec3 hdr_color) {
        return hdr_color / (vec3(1.0) + hdr_color);
    }

    // 线性 RGB 转换为 sRGB
    vec3 linear_to_srgb(vec3 color) {
        color = max(color, vec3(0.0));

        vec3 low = 12.92 * color;

        vec3 high =
            1.055 * pow(color, vec3(1.0 / 2.4))
            - 0.055;

        return mix(
            high,
            low,
            lessThanEqual(color, vec3(0.0031308))
        );
    }

    void main() {
        // 读取第一遍渲染的颜色
        vec4 hdr_sample = texture(u_hdr_texture, v_uv);

        // 当前示例用 alpha=0 标记没有模型覆盖的背景
        // 保持原来窗口的背景颜色
        if (hdr_sample.a == 0.0) {
            out_color = vec4(0.08, 0.10, 0.14, 1.0);
            return;
        }

        vec3 color = max(hdr_sample.rgb, vec3(0.0));

        // 粗糙度、金属度直接显示原始参数
        if (u_debug_mode == 2 || u_debug_mode == 3) {
            out_color = vec4(color, 1.0);
            return;
        }

        // 仅对正常 PBR 光照结果执行曝光和色调映射
        if (u_debug_mode == 0) {

            // EV 每增加 1，曝光亮度翻倍
            float exposure = exp2(u_exposure_ev);

            color *= exposure;

            // 压缩高动态范围
            if (u_tone_mapping) {
                color = tone_map_reinhard(color);
            }
        }

        // 正常光照和基础颜色视图都需要 sRGB 编码
        out_color = vec4(
            linear_to_srgb(color),
            1.0
        );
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

    // 垂直视场角，平移与投影矩阵共用
    const float fov_y = math3d::radians(38.0f);

    // 获取模型矩阵在着色器中的 uniform 位置
    const GLint model_location = glGetUniformLocation(shader_program, "u_model");

    // ================= 材质参数位置 =================
    const GLint use_textures_location =
        glGetUniformLocation(
            shader_program,
            "u_use_textures"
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

    // 基础颜色贴图
    const std::string base_color_path =
        model_directory + "texture_pbr_v130.png";

    // 粗糙度贴图
    const std::string roughness_path =
        model_directory + "texture_pbr_v130_roughness.png";

    // 金属度贴图
    const std::string metallic_path =
        model_directory + "texture_pbr_v130_metallic.png";

    // ================= 加载模型数据 =================

    std::vector<gl_vertex> vertices;
    std::vector<unsigned int> indices;

    // 场景地面高度
    constexpr float ground_y = -1.05f;
    if (!load_gl_obj(
            obj_path,
            1.8f,       // 模型高度
            ground_y,   // 模型底部高度
            34.0f,      // 模型朝向
            vertices,
            indices
        )) {
        glDeleteProgram(shader_program);
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    // ================= 加载 PBR 材质纹理 =================
    // 纹理数组下标同时对应后续使用的纹理单元编号
    const GLuint textures[3] = {
        // 纹理单元 0：基础颜色
        load_gl_texture(
            base_color_path.c_str(),
            gl_texture_type::BASE_COLOR
        ),

        // 纹理单元 1：粗糙度
        load_gl_texture(
            roughness_path.c_str(),
            gl_texture_type::ROUGHNESS
        ),

        // 纹理单元 2：金属度
        load_gl_texture(
            metallic_path.c_str(),
            gl_texture_type::METALLIC
        )
    };

    // 检查三张纹理是否全部加载成功
    if (textures[0] == 0 ||
        textures[1] == 0 ||
        textures[2] == 0) {

        glDeleteTextures(3, textures);
        glDeleteProgram(shader_program);

        glfwDestroyWindow(window);
        glfwTerminate();

        return 1;
    }

    // 创建后处理着色器程序
    const GLuint post_program =
        create_shader_program(
            post_vertex_shader_source,
            post_fragment_shader_source
        );

    if (post_program == 0) {
        glDeleteTextures(3, textures);
        glDeleteProgram(shader_program);

        glfwDestroyWindow(window);
        glfwTerminate();

        return 1;
    }

    // 激活后处理程序
    glUseProgram(post_program);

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

    // 限制 OpenGL Mesh 的生命周期
{
    // HDR 离屏渲染目标
    gl_hdr_framebuffer hdr_buffer;

    // ================= HDR 纹理上传测试 =================

    // 用于显示 CPU 上传图像的 OpenGL 纹理
    gl_image_texture uploaded_texture;

    // 测试图像分辨率
    constexpr int test_width = 1280;
    constexpr int test_height = 720;

    // CPU 生成的 RGB 浮点图像
    std::vector<float3> test_pixels(
        static_cast<size_t>(test_width) * test_height
    );

    // 生成一张线性 HDR 渐变测试图
    for (int y = 0; y < test_height; ++y) {

        for (int x = 0; x < test_width; ++x) {

            // 当前像素的一维索引
            const size_t index =
                static_cast<size_t>(y) * test_width + x;

            // 归一化水平和垂直坐标
            const float u =
                static_cast<float>(x) / (test_width - 1);

            const float v =
                static_cast<float>(y) / (test_height - 1);

            // 红色从左向右增强，最大值为 4
            // 绿色从下向上增强，最大值为 4
            // 蓝色保持固定
            test_pixels[index] = make_float3(
                4.0f * u,
                4.0f * v,
                0.1f
            );
        }
    }

    // 将 CPU 图像上传到 OpenGL 浮点纹理
    if (!uploaded_texture.upload(
            test_pixels.data(),
            test_width,
            test_height
        )) {

        std::fprintf(
            stderr,
            "HDR texture upload failed.\n"
        );
    }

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
            use_textures_location,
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

    // ===================== 主循环 =========================
    while(!glfwWindowShouldClose(window)){
        glfwPollEvents();
        const input_frame frame = app_input.consume_frame();

        // 按下鼠标中键，循环切换材质调试视图
        if (frame.was_mouse_pressed(mouse_button::MIDDLE)) {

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

        // 最小化时暂停渲染和性能统计
        if (current_fb_width <= 0 || current_fb_height <= 0) {

            glfwWaitEventsTimeout(0.1);

            // 避免将最小化等待时间计入正常渲染帧率
            last_time = glfwGetTime();
            stats.reset(last_time);

            continue;
        }

        // 保证 HDR 渲染目标与实际窗口帧缓冲尺寸一致
        if (!hdr_buffer.resize(
                current_fb_width,
                current_fb_height
            )) {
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

        // ================= 绑定 PBR 材质纹理 =================
        // 纹理单元 0：基础颜色
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, textures[0]);

        // 纹理单元 1：粗糙度
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, textures[1]);

        // 纹理单元 2：金属度
        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_2D, textures[2]);

        // 恢复默认激活的纹理单元
        glActiveTexture(GL_TEXTURE0);

        // ================= 绘制奶龙 =================
        // 奶龙使用三张 PBR 材质贴图
        glUniform1i(
            use_textures_location,
            GL_TRUE
        );

        draw_scene_mesh(nailong);

        // ================= 绘制地面 =================
        // 原始地面边长为 2
        // 放大 8 倍后，实际边长为 16
        draw_solid_object(
            ground,

            // 世界空间位置
            math3d::vec3(0.0f, ground_y, 0.0f),

            // 缩放比例
            math3d::vec3(8.0f, 1.0f, 8.0f),

            // 浅灰色地面
            math3d::vec3(0.45f, 0.48f, 0.52f),

            0.85f,  // 粗糙度
            0.0f    // 金属度
        );

        // ================= 左侧金属球 =================
        draw_solid_object(
            sphere,

            // 球心位置
            math3d::vec3(-2.25f, -0.60f, 0.0f),

            // 半径 0.45
            math3d::vec3(0.45f, 0.45f, 0.45f),

            // 银灰色金属
            math3d::vec3(0.72f, 0.82f, 0.95f),

            0.30f,  // 较低粗糙度
            1.0f    // 完全金属
        );
        // ================= 前方绿色球 =================

        draw_solid_object(
            sphere,

            math3d::vec3(0.0f, -0.68f, 2.0f),

            math3d::vec3(0.37f, 0.37f, 0.37f),

            math3d::vec3(0.22f, 0.65f, 0.30f),

            0.90f,  // 高粗糙度
            0.0f    // 非金属
        );
        // ================= 右侧光滑材质球 =================

        draw_solid_object(
            sphere,

            math3d::vec3(2.10f, -0.72f, 0.20f),

            math3d::vec3(0.33f, 0.33f, 0.33f),

            math3d::vec3(0.90f, 0.20f, 0.08f),

            0.18f,  // 光滑表面
            0.0f    // 非金属
        );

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

        // 上传当前材质调试模式
        glUniform1i(
            post_debug_mode_location,
            debug_mode
        );

        // // 将第一遍渲染生成的 HDR 纹理绑定到纹理单元 0
        // glActiveTexture(GL_TEXTURE0);

        // glBindTexture(
        //     GL_TEXTURE_2D,
        //     hdr_buffer.color_texture()
        // );

        // 测试 CPU 上传的 HDR 图像
        uploaded_texture.bind(0);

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

        // ================= 实时性能统计 =================

        // 每完成一帧更新计数，每 0.5 秒刷新一次标题
        if (stats.update(glfwGetTime())) {

            char title[512] = {};

            std::snprintf(
                title,
                sizeof(title),

                "CUDA Hybrid Renderer | %s | %dx%d"
                " | %.1f FPS | %.2f ms"
                " | %zu Tris | %u Draws"
                " | EV %.1f | TM %s | VSync %s",

                // 当前显示模式
                debug_mode_names[debug_mode],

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

            // 更新 GLFW 窗口标题
            glfwSetWindowTitle(window, title);
        }
    }
    // 主循环结束，释放全屏三角形的 VAO
    glDeleteVertexArrays(1, &fullscreen_vao);

}
    // 释放材质纹理
    glDeleteTextures(3, textures);

    // 释放两套着色器程序
    glDeleteProgram(post_program);
    glDeleteProgram(shader_program);

    glfwDestroyWindow(window);
    glfwTerminate();

    return 0;
}