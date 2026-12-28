#pragma once

struct GLFWwindow;
struct input_frame;
struct app_state;
class scene;
class selection;

// 单窗口 UI。必须在 GLFW 窗口和 GL 上下文销毁前释放。
class editor_ui {
    bool ready_ = false;
    bool visible_ = true;
public:
    editor_ui() = default;
    ~editor_ui();
    editor_ui(const editor_ui&) = delete;
    editor_ui& operator=(const editor_ui&) = delete;

    bool initialize(GLFWwindow* window);
    void prepare(input_frame& input, app_state& state, scene& world, selection& current);
    bool draw() const;
};
