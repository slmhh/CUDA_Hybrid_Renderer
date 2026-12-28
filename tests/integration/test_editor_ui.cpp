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

static int test_inspector() {
    input events;
    gl_window window;
    std::string error;
    CHECK(window.open(1280,720,"Inspector",error,false));
    events.attach(window.get());
    editor_ui ui;
    CHECK(ui.initialize(window.get()));
    app_state state;
    scene world;
    const auto a = world.add_mesh("A",1);
    const auto b = world.add_mesh("B",1);
    const auto sphere = world.add_solid("Ball",{});
    const auto lamp = world.add_light("Lamp",{});
    selection current;
    CHECK(current.select(world,a));
    auto& io = ImGui::GetIO();
    auto tick = [&] {
        input_frame frame{};
        ui.prepare(frame,state,world,current);
    };
    tick();
    tick();
    auto drag = [&](float x, float y, float dx = 0) {
        io.AddMousePosEvent(x,y);
        tick();
        io.AddMouseButtonEvent(0,true);
        tick();
        if (dx) {
            io.AddMousePosEvent(x+dx,y);
            tick();
        }
        io.AddMouseButtonEvent(0,false);
        tick();
    };
    // 右侧面板默认宽 340，标题栏下第一行是名称，后续各项按默认行高排列。
    const float left = io.DisplaySize.x - 16 - 340 + ImGui::GetStyle().WindowPadding.x;
    const float step = ImGui::GetFrameHeightWithSpacing();
    const float name_y = 16 + ImGui::GetFrameHeight()*1.5f + ImGui::GetStyle().WindowPadding.y;
    const auto rev = world.revision();
    drag(left+35,name_y);
    io.AddInputCharactersUTF8("long_object_name_123");
    tick();
    CHECK(world.find(a)->name.find("long_object_name_123") != std::string::npos);
    CHECK(world.revision() == rev);
    drag(left+9,name_y+step);
    CHECK(!world.find(a)->visible && world.find(b)->visible);
    drag(left+30,name_y+3*step,20);
    CHECK(world.find(a)->local_transform().position.x > 0);
    drag(left+30,name_y+4*step,20);
    CHECK(std::abs(world.find(a)->local_transform().rotation.x - math3d::radians(10)) < 0.001f);
    const float color_y = name_y + 7*step + ImGui::GetTextLineHeightWithSpacing();
    drag(left+9,color_y);
    CHECK(world.materials().get(a).base_color.has_value());
    drag(left+9,color_y+step);
    drag(left+75,color_y+step);
    CHECK(world.materials().get(a).roughness.value_or(1.f) < 0.5f);
    drag(left+9,color_y+2*step);
    CHECK(world.materials().get(a).metallic.has_value() && world.materials().get(b).empty());
    drag(left+130,color_y+3*step);
    CHECK(world.materials().get(a).empty());
    CHECK(current.select(world,sphere));
    tick();
    drag(left+35,name_y+5*step,20);
    const auto s = world.find(sphere)->local_transform().scale;
    CHECK(s.x > 1 && s.x == s.y && s.y == s.z);
    CHECK(current.select(world,b));
    tick();
    // 同一行连续点击不同位置，避免 ImGui 把第二次拖动解释成双击输入。
    drag(left+12,name_y+5*step,20);
    CHECK(world.find(b)->local_transform().scale.x > 1);
    CHECK(world.set_scale(b,{1,1,1}) && world.set_parent(sphere,b));
    tick();
    drag(left+48,name_y+5*step,20);
    CHECK(world.find(b)->local_transform().scale.x == 1);
    float radius = 0;
    CHECK(extract_sphere_radius(world.find(sphere)->world_matrix(),radius));
    CHECK(current.select(world,lamp));
    tick();
    drag(left+35,name_y+8*step,20);
    drag(left+35,name_y+9*step,20);
    CHECK(world.find(lamp)->light().intensity > 4 && world.find(lamp)->light().radius > 0.6f);
    CHECK(world.remove(lamp));
    tick();
    CHECK(!current.valid(world) && ui.draw() && glGetError() == GL_NO_ERROR);
    return 0;
}

int main() {
    CHECK(test_inspector() == 0);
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
