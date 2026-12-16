// OpenGL
#include <GL/glew.h>
#include <GLFW/glfw3.h>

// 输入、数学库、相机
#include "../../src/core/input.hpp"
#include "../../src/core/math3d.hpp"
#include "../../src/core/orbit_camera.hpp"

// OpenGL Mesh
#include "../../src/rendering/rasterizer/gl_mesh.hpp"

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

    glfwSwapInterval(1);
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

    // 镜面反射强度
    uniform float u_specular_strength;

    // 高光指数，越大高光越集中
    uniform float u_shininess;

    // 将线性 RGB 转换为 sRGB，供显示器显示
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
        // ================= 材质属性采样 =================

        // 基础颜色，OpenGL 自动执行 sRGB -> Linear
        vec3 base_color =
            texture(u_base_color_texture, v_uv).rgb;

        // 粗糙度，直接读取线性 R 通道
        float roughness =
            texture(u_roughness_texture, v_uv).r;

        // 金属度，直接读取线性 R 通道
        float metallic =
            texture(u_metallic_texture, v_uv).r;

        // ================= 材质调试视图 =================

        // 模式 1：显示基础颜色，不计算光照
        if (u_debug_mode == 1) {
            out_color = vec4(
                linear_to_srgb(base_color),
                1.0
            );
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

        // N：表面单位法线
        vec3 N = normalize(v_world_normal);

        // L：表面指向光源的单位方向
        vec3 L = normalize(u_light_direction);

        // V：表面指向摄像机的单位方向
        vec3 V = normalize(
            u_camera_position - v_world_position
        );

        // ================= 环境光 =================

        vec3 ambient =
            base_color * u_ambient_color;

        // ================= 漫反射 =================

        float NdotL = max(dot(N, L), 0.0);

        vec3 diffuse =
            base_color * u_light_color * NdotL;

        // ================= 镜面反射 =================

        vec3 specular = vec3(0.0);

        // 只在朝向光源和摄像机的表面计算高光
        if (NdotL > 0.0 && dot(N, V) > 0.0) {

            // 半程向量
            vec3 H = normalize(L + V);

            // 法线与半程向量的夹角余弦
            float NdotH = max(dot(N, H), 0.0);

            // Blinn-Phong 高光因子
            float specular_factor = pow(
                NdotH,
                u_shininess
            );

            // 镜面反射颜色
            specular =
                u_light_color
                * u_specular_strength
                * specular_factor;
        }

        // ================= 光照合成 =================

        vec3 final_color =
            ambient + diffuse + specular;

        // 线性空间转换回 sRGB
        out_color = vec4(
            linear_to_srgb(final_color),
            1.0
        );
    }
    )";

    const GLuint vertex_shader =
        compile_shader(GL_VERTEX_SHADER, vertex_shader_source);
    const GLuint fragment_shader =
        compile_shader(GL_FRAGMENT_SHADER, fragment_shader_source);

    if (vertex_shader == 0 || fragment_shader == 0) {
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    const GLuint shader_program = glCreateProgram();
    glAttachShader(shader_program, vertex_shader);
    glAttachShader(shader_program, fragment_shader);
    glLinkProgram(shader_program);

    GLint link_success = GL_FALSE;
    glGetProgramiv(shader_program, GL_LINK_STATUS, &link_success);

    if (link_success == GL_FALSE) {
        char log[512] = {};
        glGetProgramInfoLog(shader_program, sizeof(log), nullptr, log);
        std::fprintf(stderr, "Shader linking failed:\n%s\n", log);

        glDeleteProgram(shader_program);
        glDeleteShader(vertex_shader);
        glDeleteShader(fragment_shader);
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    // 链接完成后，程序对象已经包含着色器代码，可以删除独立的着色器对象。
    glDeleteShader(vertex_shader);
    glDeleteShader(fragment_shader);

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

    // 略带暖色的方向光
    const math3d::vec3 light_color(
        1.0f,
        0.95f,
        0.9f
    );

    // 环境光，用于近似间接光照
    const math3d::vec3 ambient_color(
        0.25f,
        0.25f,
        0.25f
    );

    // 镜面反射强度，控制高光亮度
    constexpr float specular_strength = 0.35f;

    // 高光指数，控制高光的集中程度
    constexpr float shininess = 64.0f;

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

    // 镜面反射强度
    const GLint specular_strength_location =
        glGetUniformLocation(
            shader_program,
            "u_specular_strength"
        );

    // 高光指数
    const GLint shininess_location =
        glGetUniformLocation(
            shader_program,
            "u_shininess"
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

    // 上传镜面反射强度
    glUniform1f(
        specular_strength_location,
        specular_strength
    );

    // 上传高光指数
    glUniform1f(
        shininess_location,
        shininess
    );


    // 初始相机位于奶龙前方略偏上的位置
    const orbit_camera initial_camera(
        math3d::vec3(2.0f, 0.8f, 3.0f),
        math3d::vec3(0.0f, 0.0f, 0.0f)
    );

    // 实际参与交互的相机
    orbit_camera cam = initial_camera;

    // 垂直视场角，平移与投影矩阵共用
    const float fov_y = math3d::radians(45.0f);

    // 获取模型矩阵在着色器中的 uniform 位置
    const GLint model_location = glGetUniformLocation(shader_program, "u_model");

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

    if (!load_gl_obj(
            obj_path,
            2.0f,   // 模型目标高度
            -1.0f,  // 模型底部高度
            34.0f,  // 模型朝向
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

    // 限制 OpenGL Mesh 的生命周期
{
    // 创建奶龙模型的 OpenGL GPU 资源
    gl_mesh nailong(
        vertices.data(),
        vertices.size(),
        indices.data(),
        indices.size()
    );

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
    // 当前材质调试模式
    int debug_mode = 0;

    // 各模式对应的名称
    const char* debug_mode_names[] = {
        "Blinn-Phong",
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

        // 最小化时尺寸可能为0，跳过渲染避免除零
        if(current_fb_width <= 0 || current_fb_height <= 0){
            glfwWaitEventsTimeout(0.1);
            continue;
        }

        // 根据帧缓冲区尺寸计算宽高比
        const float aspect =
            static_cast<float>(current_fb_width)
            / static_cast<float>(current_fb_height);

        // 平移矩阵
        const math3d::mat4 translation = math3d::translate(model_position);

        // 旋转矩阵
        const math3d::mat4 rotation = math3d::rotate_y(model_rotation_y);

        // 缩放矩阵
        const math3d::mat4 scaling = math3d::scale(model_scale);

        // 组合为最终模型矩阵
        // 对顶点的实际作用顺序：缩放 -> 旋转 -> 平移
        const math3d::mat4 model = translation * rotation * scaling;

        // 每一帧根据最新相机状态生成视图矩阵
        const math3d::mat4 view = cam.view_matrix();

        // 生成透视投影矩阵
        const math3d::mat4 projection = math3d::perspective(
            fov_y,
            aspect,
            0.1f,
            100.0f
        );


        glClearColor(0.08f, 0.10f, 0.14f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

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

        nailong.draw();
        glfwSwapBuffers(window);
    }

} // cube 在这里析构，自动释放 VAO、VBO、EBO

    glDeleteTextures(3, textures);
    glDeleteProgram(shader_program);

    glfwDestroyWindow(window);
    glfwTerminate();

    return 0;
}