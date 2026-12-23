#pragma once

#include <string>

struct GLFWwindow;

// 只在主线程创建和销毁。先声明窗口，再声明依赖它的 GL 资源，保证上下文最后销毁。
class gl_window {
    GLFWwindow* window_ = nullptr;
public:
    gl_window() = default;
    ~gl_window();
    gl_window(const gl_window&) = delete;
    gl_window& operator=(const gl_window&) = delete;

    // 成功后本窗口的 OpenGL 3.3 Core 上下文为当前上下文。失败后可重试。
    bool open(int width, int height, const char* title, std::string& error, bool visible = true);
    GLFWwindow* get() const noexcept { return window_; } // 借用，调用方不能销毁
};
