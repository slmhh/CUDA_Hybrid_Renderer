#include "gl_window.hpp"
#include <GL/glew.h>
#include <GLFW/glfw3.h>

namespace {
// GLFW 是进程级资源。本模块在首个窗口初始化时启动，最后一个窗口退出时终止。
unsigned live_windows = 0;

void update_viewport(GLFWwindow* window, int width, int height) {
    if (glfwGetCurrentContext() == window) glViewport(0, 0, width, height);
}
}

gl_window::~gl_window() {
    if (!window_) return;
    glfwDestroyWindow(window_);
    if (--live_windows == 0) glfwTerminate();
}

bool gl_window::open(int width, int height, const char* title, std::string& error, bool visible) {
    if (window_ || width <= 0 || height <= 0 || !title) {
        error = "Invalid window settings or window already open.";
        return false;
    }
    if (!live_windows && !glfwInit()) {
        error = "Failed to initialize GLFW.";
        return false;
    }

    glfwDefaultWindowHints();
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_VISIBLE, visible ? GLFW_TRUE : GLFW_FALSE);
    GLFWwindow* next = glfwCreateWindow(width, height, title, nullptr, nullptr);
    if (!next) {
        if (!live_windows) glfwTerminate();
        error = "Failed to create an OpenGL 3.3 Core window.";
        return false;
    }

    GLFWwindow* previous = glfwGetCurrentContext();
    glfwMakeContextCurrent(next);
    glewExperimental = GL_TRUE;
    const bool current = glfwGetCurrentContext() == next;
    if (!current || glewInit() != GLEW_OK) {
        glfwMakeContextCurrent(previous);
        glfwDestroyWindow(next);
        if (!live_windows) glfwTerminate();
        error = current ? "Failed to initialize GLEW." : "Failed to activate GL context.";
        return false;
    }
    // 部分驱动在 GLEW 查询 Core 扩展时留下 GL_INVALID_ENUM。
    glGetError();
    window_ = next;
    ++live_windows;
    glfwSetFramebufferSizeCallback(window_, update_viewport);
    glfwGetFramebufferSize(window_, &width, &height);
    glViewport(0, 0, width, height);
    error.clear();
    return true;
}
