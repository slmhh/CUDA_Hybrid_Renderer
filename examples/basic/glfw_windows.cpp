#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <cstdio>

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

    // 顶点着色器：接收位置和颜色，并把顶点位置传给光栅化阶段。
    const char* vertex_shader_source = R"(
    #version 330 core
    layout (location = 0) in vec3 in_position;
    layout (location = 1) in vec3 in_color;

    out vec3 vertex_color;

    void main() {
        gl_Position = vec4(in_position, 1.0);
        vertex_color = in_color;
    }
    )";

    // 片段着色器：接收插值后的颜色，作为这个像素的最终颜色。
    const char* fragment_shader_source = R"(
    #version 330 core
    in vec3 vertex_color;
    out vec4 out_color;

    void main() {
        out_color = vec4(vertex_color, 1.0);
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

    // 每个顶点存 6 个 float：位置 x/y/z，颜色 r/g/b。
    // OpenGL 的可见裁剪空间范围是 [-1, 1]。
    const float vertices[] = {
        // 位置                 // 颜色
        0.0f,  0.65f, 0.0f,    1.0f, 0.1f, 0.1f, // 顶部：红
        -0.65f, -0.55f, 0.0f,   0.1f, 1.0f, 0.1f, // 左下：绿
        0.65f, -0.55f, 0.0f,   0.1f, 0.2f, 1.0f  // 右下：蓝
    };

    GLuint vao = 0;
    GLuint vbo = 0;

    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &vbo);

    // VAO 保存顶点属性的配置；VBO 保存顶点数组本身。
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);

    // location = 0 对应着色器中的 in_position，每个顶点读 3 个 float。
    glVertexAttribPointer(
        0, 3, GL_FLOAT, GL_FALSE,
        6 * sizeof(float), nullptr
    );
    glEnableVertexAttribArray(0);

    // location = 1 对应 in_color；颜色从每组 6 个 float 中的第 4 个开始读。
    glVertexAttribPointer(
        1, 3, GL_FLOAT, GL_FALSE,
        6 * sizeof(float),
        reinterpret_cast<void*>(3 * sizeof(float))
    );
    glEnableVertexAttribArray(1);

    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);

    while (!glfwWindowShouldClose(window)) {
        if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
            glfwSetWindowShouldClose(window, true);
        }

        glClearColor(0.08f, 0.10f, 0.14f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        glUseProgram(shader_program);
        glBindVertexArray(vao);
        glDrawArrays(GL_TRIANGLES, 0, 3);

        glfwSwapBuffers(window);
        glfwPollEvents();
    }


    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(shader_program);

    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}