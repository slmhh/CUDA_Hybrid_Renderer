#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include "../../src/core/input.hpp"
#include "../../src/core/math3d.hpp"
#include "../../src/core/orbit_camera.hpp"
#include "../../src/rendering/rasterizer/gl_mesh.hpp"
#include <iterator>
#include <cstdio>
#include <algorithm>
#include <vector>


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

    layout (location = 0) in vec3 in_position;
    layout (location = 1) in vec2 in_uv;

    uniform mat4 u_model;
    uniform mat4 u_view;
    uniform mat4 u_projection;

    out vec2 v_uv;

    void main() {
        // 局部坐标 -> 世界坐标
        vec4 world_position =
            u_model * vec4(in_position, 1.0);

        // 世界坐标 -> 观察坐标
        vec4 view_position =
            u_view * world_position;

        // 观察坐标 -> 裁剪坐标
        gl_Position =
            u_projection * view_position;

        v_uv = in_uv;
    }
    )";

    // 片段着色器：用插值后的 UV 从 2D 纹理采样。
    const char* fragment_shader_source = R"(
    #version 330 core
    in vec2 v_uv;
    out vec4 out_color;

    uniform sampler2D u_texture;

    void main() {
        out_color = texture(u_texture, v_uv);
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

    // 棋盘格纹理绑定到纹理单元 0，片段着色器中的 u_texture 从该单元采样。
    // glUniform1i 作用于当前 program，所以先调用 glUseProgram。
    glUseProgram(shader_program);
    glUniform1i(glGetUniformLocation(shader_program, "u_texture"), 0);

    // 保存初始相机状态，按 R 时恢复
    const orbit_camera initial_camera(
        math3d::vec3(2.0f, 1.5f, 4.0f),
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

    // ---------------------------------------------------------------------------
    // 1. CPU 生成棋盘格图像。
    //    每个像素 3 字节 RGB，行优先存储；第 0 行对应 OpenGL 的 v = 0（下边）。
    // ---------------------------------------------------------------------------
    constexpr int texture_width = 256;
    constexpr int texture_height = 256;
    constexpr int cell_size = 32; // 256 / 32 = 8

    std::vector<unsigned char> checkerboard_pixels(
        static_cast<size_t>(texture_width) * texture_height * 3,
        0
    );

    for(int y = 0;y < texture_height;y++){
        for(int x = 0;x < texture_width;x++){
            const bool light_cell = ((x / cell_size) + (y / cell_size)) % 2 == 0;
            const unsigned char base = light_cell ? 230 : 35;

            unsigned char r = base;
            unsigned char g = base;
            unsigned char b = base;

            // 四个角颜色不同，用来判断方向
            if(x < cell_size && y < cell_size){
            r = 255; g = 0;   b = 0;   // 左下：红
            }
            else if(x >= texture_width - cell_size && y < cell_size){
                r = 0;   g = 255; b = 0;   // 右下：绿
            }
            else if(x < cell_size && y >= texture_height - cell_size){
                r = 0;   g = 0;   b = 255; // 左上：蓝
            }
            else if(x >= texture_width - cell_size && y >= texture_height - cell_size){
                r = 255; g = 255; b = 0;   // 右上：黄
            }

            const size_t offset = (static_cast<size_t>(y) * texture_width + x) * 3;

            checkerboard_pixels[offset + 0] = r;
            checkerboard_pixels[offset + 1] = g;
            checkerboard_pixels[offset + 2] = b;
        }
    }

    // ---------------------------------------------------------------------------
    // 2. 创建并上传 2D 纹理。
    // ---------------------------------------------------------------------------
    GLuint texture = 0;
    glGenTextures(1,&texture);
    glBindTexture(GL_TEXTURE_2D, texture);

    // 按 1 字节对齐读取每行，避免 RGB 行宽不是 4 的倍数时错位。
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    glTexImage2D(
        GL_TEXTURE_2D,
        0,                  // mipmap 层级 0
        GL_RGB8,            // GPU 内部格式
        texture_width,
        texture_height,
        0,                  // 无边框
        GL_RGB,             // CPU 数据格式
        GL_UNSIGNED_BYTE,   // CPU 数据类型
        checkerboard_pixels.data()
    );

    // 放大/缩小都用最近邻采样，保持格子边界清晰。
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    // 不让 UV 越界时重复纹理。
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glBindTexture(GL_TEXTURE_2D, 0);

    // 立方体中心位于原点，边长为2。
    // 每个面使用4个独立顶点，每个顶点包含 xyz 和 uv。
    // 从立方体外部观察，每个面的顶点均按逆时针排列。
    const gl_vertex vertices[] = {

        // ================= 正面 +Z =================
        // 位置 xyz              // UV
        -1.0f, -1.0f,  1.0f,     0.0f, 0.0f, // 0
        1.0f, -1.0f,  1.0f,     1.0f, 0.0f, // 1
        1.0f,  1.0f,  1.0f,     1.0f, 1.0f, // 2
        -1.0f,  1.0f,  1.0f,     0.0f, 1.0f, // 3

        // ================= 背面 -Z =================
        1.0f, -1.0f, -1.0f,     0.0f, 0.0f, // 4
        -1.0f, -1.0f, -1.0f,     1.0f, 0.0f, // 5
        -1.0f,  1.0f, -1.0f,     1.0f, 1.0f, // 6
        1.0f,  1.0f, -1.0f,     0.0f, 1.0f, // 7

        // ================= 左面 -X =================
        -1.0f, -1.0f, -1.0f,     0.0f, 0.0f, // 8
        -1.0f, -1.0f,  1.0f,     1.0f, 0.0f, // 9
        -1.0f,  1.0f,  1.0f,     1.0f, 1.0f, // 10
        -1.0f,  1.0f, -1.0f,     0.0f, 1.0f, // 11

        // ================= 右面 +X =================
        1.0f, -1.0f,  1.0f,     0.0f, 0.0f, // 12
        1.0f, -1.0f, -1.0f,     1.0f, 0.0f, // 13
        1.0f,  1.0f, -1.0f,     1.0f, 1.0f, // 14
        1.0f,  1.0f,  1.0f,     0.0f, 1.0f, // 15

        // ================= 顶面 +Y =================
        -1.0f,  1.0f,  1.0f,     0.0f, 0.0f, // 16
        1.0f,  1.0f,  1.0f,     1.0f, 0.0f, // 17
        1.0f,  1.0f, -1.0f,     1.0f, 1.0f, // 18
        -1.0f,  1.0f, -1.0f,     0.0f, 1.0f, // 19

        // ================= 底面 -Y =================
        -1.0f, -1.0f, -1.0f,     0.0f, 0.0f, // 20
        1.0f, -1.0f, -1.0f,     1.0f, 0.0f, // 21
        1.0f, -1.0f,  1.0f,     1.0f, 1.0f, // 22
        -1.0f, -1.0f,  1.0f,     0.0f, 1.0f  // 23
    };

    // 每个面由两个三角形组成
    const unsigned int indices[] = {
        0,  1,  2,    0,  2,  3, // 正面
        4,  5,  6,    4,  6,  7, // 背面
        8,  9, 10,    8, 10, 11, // 左面
        12, 13, 14,   12, 14, 15, // 右面
        16, 17, 18,   16, 18, 19, // 顶面
        20, 21, 22,   20, 22, 23  // 底面
    };

    // 限制 OpenGL Mesh 的生命周期
{
    // 创建立方体 Mesh，并将数据上传到 GPU
    gl_mesh cube(
        vertices,
        std::size(vertices),
        indices,
        std::size(indices)
    );

    // ================= 模型变换参数 =================
    // 模型在世界空间中的位置
    math3d::vec3 model_position(0.0f, 0.0f, 0.0f);

    // 模型绕 Y 轴的旋转角度，单位为弧度
    float model_rotation_y = 0.0f;

    // 模型沿三个轴的缩放比例
    const math3d::vec3 initial_scale(1.5f, 0.5f, 1.0f);
    math3d::vec3 model_scale = initial_scale;

    // 每秒移动2个世界坐标单位
    constexpr float move_speed = 2.0f;

    // 每秒旋转90度
    const float rotate_speed = math3d::radians(90.0f);

    // 上一帧的时间，用于计算帧时间
    double last_time = glfwGetTime();

    // ===================== 主循环 =========================
    while(!glfwWindowShouldClose(window)){
        glfwPollEvents();
        const input_frame frame = app_input.consume_frame();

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

        // 激活纹理单元 0，并绑定棋盘格纹理。
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, texture);

        cube.draw();
        glfwSwapBuffers(window);
    }

} // cube 在这里析构，自动释放 VAO、VBO、EBO

    glDeleteTextures(1, &texture);
    glDeleteProgram(shader_program);

    glfwDestroyWindow(window);
    glfwTerminate();

    return 0;
}