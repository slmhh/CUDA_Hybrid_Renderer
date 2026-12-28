#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include "../../src/core/app_state.hpp"
#include "../../src/editor/editor_ui.hpp"
#include "../../src/platform/gl_window.hpp"

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "Line %d failed: %s\n", __LINE__, #expr); return 1; \
} } while (false)

int main() {
    input events;
    gl_window window;
    std::string error;
    CHECK(window.open(640, 360, "Editor UI", error, false));
    events.attach(window.get());
    app_state state;
    for (int pass = 0; pass < 2; ++pass) {
        editor_ui ui;
        CHECK(ui.initialize(window.get()));
        CHECK(!ui.initialize(window.get()));
        CHECK(glfwGetWindowUserPointer(window.get()) == &events);
        input_frame frame{};
        ui.prepare(frame, state, nullptr);
        CHECK(ui.draw() && glGetError() == GL_NO_ERROR);

        ImGui::SetNextFrameWantCaptureMouse(true);
        ImGui::SetNextFrameWantCaptureKeyboard(true);
        frame.mouse_down.fill(true);
        frame.mouse_pressed.fill(true);
        frame.cursor_dx = frame.scroll_dy = 5;
        frame.keys_down[to_index(key_code::W)] = true;
        frame.keys_pressed[to_index(key_code::H)] = true;
        ui.prepare(frame, state, "Mesh");
        CHECK(!frame.mouse_down[0] && !frame.mouse_pressed[0]);
        CHECK(frame.cursor_dx == 0 && frame.scroll_dy == 0);
        CHECK(!frame.is_key_down(key_code::W) && !frame.was_key_pressed(key_code::H));
        CHECK(ui.draw());

        // 隐藏面板后，控制权交还应用。再次按 F1 可恢复绘制。
        frame.keys_pressed[to_index(key_code::F1)] = true;
        frame.scroll_dy = 1;
        ui.prepare(frame, state, nullptr);
        CHECK(!ui.draw() && frame.scroll_dy == 1);
        ui.prepare(frame, state, nullptr);
        CHECK(ui.draw() && glGetError() == GL_NO_ERROR);
    }
    CHECK(!ImGui::GetCurrentContext());
    return 0;
}
