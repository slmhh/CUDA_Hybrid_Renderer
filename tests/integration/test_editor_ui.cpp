#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include "../../src/core/app_state.hpp"
#include "../../src/editor/editor_ui.hpp"
#include "../../src/editor/object_controls.hpp"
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
        scene world;
        const auto parent = world.add_solid("Same", {});
        const auto child = world.add_solid("Same", {});
        CHECK(world.set_parent(child, parent));
        object_controls editor(world, child);
        auto prepare = [&] { ui.prepare(frame, state, world, editor.selected()); };
        prepare();
        CHECK(ui.draw() && glGetError() == GL_NO_ERROR);

        // 隐藏窗口中注入真实 ImGui 鼠标事件，检查面板与快捷键共用选择。
        auto& io = ImGui::GetIO();
        const auto& style = ImGui::GetStyle();
        const float row_y = 16 + ImGui::GetFrameHeight() + style.WindowPadding.y +
            ImGui::GetTextLineHeight() + 2 * style.ItemSpacing.y + 1 + ImGui::GetFrameHeight()/2;
        auto click = [&](float x, float y) {
            io.AddMousePosEvent(x,y);
            prepare();
            io.AddMouseButtonEvent(0,true);
            prepare();
            io.AddMouseButtonEvent(0,false);
            prepare();
        };
        const auto rev = world.revision();
        click(430, row_y);
        CHECK(editor.selected().selected_id() == parent && world.revision() == rev);
        click(337, row_y);
        CHECK(!world.find(parent)->visible && world.find(child)->visible);
        CHECK(world.revision() == rev + 1);
        // 折叠父节点后点击原子行位置，不应再选到它。
        const float arrow_x = 314 + style.WindowPadding.x + ImGui::GetFrameHeight() + 5 +
                              ImGui::GetFontSize()/2;
        click(arrow_x, row_y);
        click(430, row_y + ImGui::GetFrameHeightWithSpacing());
        CHECK(editor.selected().selected_id() == parent);
        click(arrow_x, row_y);
        click(430, row_y + ImGui::GetFrameHeightWithSpacing());
        CHECK(editor.selected().selected_id() == child);
        CHECK(world.revision() == rev + 1);
        frame.keys_pressed[to_index(key_code::TAB)] = true;
        editor.update(world,frame,0);
        CHECK(editor.selected().selected_id() == parent);
        frame = {};

        ImGui::SetNextFrameWantCaptureMouse(true);
        ImGui::SetNextFrameWantCaptureKeyboard(true);
        frame.mouse_down.fill(true);
        frame.mouse_pressed.fill(true);
        frame.cursor_dx = frame.scroll_dy = 5;
        frame.keys_down[to_index(key_code::W)] = true;
        frame.keys_pressed[to_index(key_code::H)] = true;
        prepare();
        CHECK(!frame.mouse_down[0] && !frame.mouse_pressed[0]);
        CHECK(frame.cursor_dx == 0 && frame.scroll_dy == 0);
        CHECK(!frame.is_key_down(key_code::W) && !frame.was_key_pressed(key_code::H));
        CHECK(ui.draw());

        // 隐藏面板后，控制权交还应用。再次按 F1 可恢复绘制。
        frame.keys_pressed[to_index(key_code::F1)] = true;
        frame.scroll_dy = 1;
        prepare();
        CHECK(!ui.draw() && frame.scroll_dy == 1);
        prepare();
        CHECK(ui.draw() && glGetError() == GL_NO_ERROR);
    }
    CHECK(!ImGui::GetCurrentContext());
    return 0;
}
