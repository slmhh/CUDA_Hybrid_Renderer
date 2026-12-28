#include "editor_ui.hpp"
#include "selection.hpp"
#include "hierarchy_panel.hpp"
#include "inspector_panel.hpp"
#include "../core/app_state.hpp"
#include <imgui.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_opengl3.h>

bool editor_ui::initialize(GLFWwindow* window) {
    if (!window || ready_ || ImGui::GetCurrentContext()) return false;
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::GetIO().IniFilename = nullptr; // 避免在样例目录生成 imgui.ini
    ImGui::StyleColorsDark();
    auto& style = ImGui::GetStyle();
    style.WindowRounding = 8;
    style.FrameRounding = 4;
    style.WindowPadding = {14, 12};
    style.ItemSpacing = {8, 9};
    style.Colors[ImGuiCol_TitleBgActive] = {0.08f,0.27f,0.32f,1};
    style.Colors[ImGuiCol_CheckMark] = {0.3f,0.88f,0.77f,1};

    // input::attach 先安装应用回调。true 让 ImGui 链式调用原回调。
    if (!ImGui_ImplGlfw_InitForOpenGL(window, true)) {
        ImGui::DestroyContext();
        return false;
    }
    if (!ImGui_ImplOpenGL3_Init("#version 330 core")) {
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
        return false;
    }
    ready_ = true;
    return true;
}

editor_ui::~editor_ui() {
    if (!ready_) return;
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
}

void editor_ui::prepare(input_frame& input, app_state& state, scene& world, selection& current) {
    if (!ready_) return;
    if (input.was_key_pressed(key_code::F1)) visible_ = !visible_;
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    const auto& io = ImGui::GetIO();
    // 只过滤本帧快照。底层 input 仍需接收松开事件，避免按键卡住。
    if (visible_ && io.WantCaptureMouse) {
        input.mouse_down.fill(false);
        input.mouse_pressed.fill(false);
        input.cursor_dx = input.cursor_dy = input.scroll_dx = input.scroll_dy = 0;
    }
    if (visible_ && io.WantCaptureKeyboard) {
        input.keys_down.fill(false);
        input.keys_pressed.fill(false);
    }
    if (visible_) {
        draw_hierarchy_panel(world, current);
        const auto* selected = current.selected_object(world);
        draw_inspector_panel(world, selected);
        ImGui::SetNextWindowPos({16,16}, ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize({284,228}, ImGuiCond_FirstUseEver);
        if (ImGui::Begin("Hybrid Renderer", nullptr, ImGuiWindowFlags_NoResize)) {
            ImGui::TextColored({0.4f,0.9f,0.8f,1}, "%s", state.mode_name());
            ImGui::Text("Selected: %s", selected ? selected->name.c_str() : "None");
            // 复用 M 键的状态切换逻辑，保持标题和统计同步。
            if (ImGui::Button(state.use_cuda() ? "Switch to OpenGL" : "Switch to CUDA", {-1, 0}))
                input.keys_pressed[to_index(key_code::M)] = true;
            ImGui::Separator();
            ImGui::SliderFloat("Exposure", &state.exposure_ev, -6, 6, "%.2f EV",
                               ImGuiSliderFlags_AlwaysClamp);
            ImGui::Checkbox("Tone mapping", &state.tone_mapping_enabled);
            ImGui::TextDisabled("F1  Hide / show controls");
        }
        ImGui::End();
    }
    // 先结束 CPU 帧，即使主循环提前 continue 也不会留下未结束的 NewFrame。
    ImGui::Render();
}

bool editor_ui::draw() const {
    if (!ready_ || !visible_) return false;
    auto* data = ImGui::GetDrawData();
    if (!data || !data->TotalVtxCount) return false;
    ImGui_ImplOpenGL3_RenderDrawData(data);
    return true;
}
