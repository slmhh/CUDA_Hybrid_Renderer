#include "hierarchy_panel.hpp"
#include "selection.hpp"
#include <imgui.h>
#include <algorithm>
#include <cstdio>

namespace {
const char* type_name(const scene_object& obj) {
    if (obj.is_light()) return "Light";
    if (obj.is_mesh()) return "Mesh";
    return obj.solid.type == solid_type::sphere ? "Sphere" : "Plane";
}

bool object_row(scene& world, selection& current, const scene_object& obj,
                std::size_t depth, bool has_children) {
    // 用完整的 64 位对象编号区分同名对象，改名和数组换位不改变展开状态。
    char key[24];
    std::snprintf(key, sizeof(key), "%llu", static_cast<unsigned long long>(obj.id()));
    ImGui::PushID(key);
    bool visible = obj.visible;
    if (ImGui::Checkbox("##visible", &visible)) world.set_visible(obj.id(), visible);
    ImGui::SetItemTooltip("Show / hide this object (H when selected)");
    ImGui::SameLine(0, 5 + 15.0f * depth);
    ImGui::AlignTextToFramePadding();
    auto flags = ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAvailWidth |
                 ImGuiTreeNodeFlags_NoTreePushOnOpen | ImGuiTreeNodeFlags_DefaultOpen;
    if (!has_children) flags |= ImGuiTreeNodeFlags_Leaf;
    if (current.selected_id() == obj.id()) flags |= ImGuiTreeNodeFlags_Selected;
    if (!visible) ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
    const bool expanded = ImGui::TreeNodeEx("node", flags, "%s",
        obj.name.empty() ? "(unnamed)" : obj.name.c_str());
    if (!visible) ImGui::PopStyleColor();
    if (ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen()) current.select(world, obj.id());
    ImGui::SetItemTooltip("%s  /  ID %s%s", type_name(obj), key, visible ? "" : "  /  Hidden");
    ImGui::PopID();
    return expanded;
}
}

void draw_hierarchy_panel(scene& world, selection& current) {
    if (!current.valid(world)) current.clear();
    const float height = ImGui::GetIO().DisplaySize.y;
    ImGui::SetNextWindowPos(height < 440 ? ImVec2(314,16) : ImVec2(16,256), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize({284, std::clamp(height - (height < 440 ? 32 : 272), 160.f, 354.f)},
                             ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Hierarchy", nullptr, ImGuiWindowFlags_HorizontalScrollbar)) {
        ImGui::TextDisabled("Scene  /  %zu objects", world.size());
        ImGui::Separator();
        if (world.empty()) ImGui::TextDisabled("Empty scene");
        if (!world.visit_hierarchy([&](const scene_object& obj, std::size_t depth, bool children) {
                return object_row(world, current, obj, depth, children);
            })) ImGui::TextUnformatted("Invalid scene hierarchy");
    }
    ImGui::End();
}
