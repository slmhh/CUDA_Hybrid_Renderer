#include "inspector_panel.hpp"
#include "../scene/scene.hpp"
#include <imgui.h>
#include <algorithm>
#include <cstdio>
#include <string>

namespace {
constexpr auto clamp_input = ImGuiSliderFlags_AlwaysClamp;

bool spherical(const scene_object& obj) {
    return obj.is_light() || (obj.is_solid() && obj.solid.type == solid_type::sphere);
}

// 使用临时数组，避免假定 vec3 三个成员之间没有填充。
bool drag_xyz(const char* label, math3d::vec3& v, float speed, float low, float high) {
    float xyz[]{v.x, v.y, v.z};
    if (!ImGui::DragFloat3(label, xyz, speed, low, high, "%.3f", clamp_input)) return false;
    v = {xyz[0], xyz[1], xyz[2]};
    return true;
}

bool edit_rgb(const char* label, math3d::vec3& v) {
    float rgb[]{v.x, v.y, v.z};
    if (!ImGui::ColorEdit3(label, rgb, ImGuiColorEditFlags_Float)) return false;
    v = {rgb[0], rgb[1], rgb[2]};
    return true;
}

void identity_fields(scene& world, const scene_object& obj) {
    // ImGui 请求扩容时同步 std::string 的长度与缓冲区，避免截断长名称。
    std::string name = obj.name;
    auto resize = [](ImGuiInputTextCallbackData* data) {
        auto& text = *static_cast<std::string*>(data->UserData);
        text.resize(data->BufTextLen);
        data->Buf = text.data();
        return 0;
    };
    if (ImGui::InputText("Name", name.data(), name.capacity() + 1,
                         ImGuiInputTextFlags_CallbackResize, resize, &name))
        world.rename(obj.id(), std::move(name));
    bool visible = obj.visible;
    if (ImGui::Checkbox("Visible", &visible)) world.set_visible(obj.id(), visible);
    ImGui::SameLine();
    const char* type = obj.is_mesh() ? "Mesh" : obj.is_light() ? "Sphere light" :
                       spherical(obj) ? "Sphere" : "Plane";
    ImGui::TextDisabled("%s  /  ID %llu", type, static_cast<unsigned long long>(obj.id()));
}

void transform_fields(scene& world, const scene_object& obj) {
    if (!ImGui::CollapsingHeader("Local transform", ImGuiTreeNodeFlags_DefaultOpen)) return;
    const transform before = obj.local_transform();
    transform next = before;
    bool changed = drag_xyz("Position", next.position, 0.01f, -10000, 10000);
    // UI 用角度。仅编辑时才转回弧度，避免每帧往返转换导致版本号变化。
    auto degrees = next.rotation / math3d::radians(1.f);
    if (drag_xyz("Rotation", degrees, 0.5f, -36000, 36000)) {
        next.rotation = degrees * math3d::radians(1.f);
        changed = true;
    }
    ImGui::SetItemTooltip("Local X, Y, Z in degrees");
    if (spherical(obj)) {
        float s = next.scale.x;
        if (ImGui::DragFloat("Scale", &s, 0.005f, 0.001f, 1000.f, "%.3f", clamp_input)) {
            next.scale = {s,s,s};
            changed = true;
        }
        ImGui::SetItemTooltip("Uniform scale keeps the shape spherical");
    } else {
        changed |= drag_xyz("Scale", next.scale, 0.005f, 0.001f, 1000.f);
    }
    if (!changed) return;
    world.set_local_transform(obj.id(), next);
    // 父级变换也可能将子球拉伸成椭球。提交渲染之前检查世界矩阵。
    bool valid = world.update_world_transforms();
    for (const auto& item : world.objects()) {
        float radius;
        if (spherical(item) && !extract_sphere_radius(item.world_matrix(), radius)) {
            valid = false;
            break;
        }
    }
    if (!valid) {
        world.set_local_transform(obj.id(), before);
        world.update_world_transforms();
        ImGui::SetTooltip("Sphere and light world scales must stay uniform.");
    }
}

// 每个通道单独继承或覆盖。勾选时才用初值创建常量，取消时恢复原材质。
template<class T>
void override_toggle(const char* id, std::optional<T>& channel, T initial) {
    bool enabled = channel.has_value();
    if (ImGui::Checkbox(id, &enabled)) {
        if (enabled) channel = initial;
        else channel.reset();
    }
    ImGui::SetItemTooltip("Override this channel with a constant");
    ImGui::SameLine();
}

void material_fields(scene& world, const scene_object& obj) {
    if (!ImGui::CollapsingHeader("PBR material", ImGuiTreeNodeFlags_DefaultOpen)) return;
    auto edit = world.materials().get(obj.id());
    const auto before = edit;
    ImGui::TextDisabled("Unchecked channels inherit the source");
    ImGui::PushItemWidth(std::max(70.f, ImGui::GetContentRegionAvail().x - 122));
    auto base = obj.is_mesh() ? math3d::vec3{1,1,1} : obj.solid.base_color;
    override_toggle("##color", edit.base_color, base);
    if (edit.base_color) edit_rgb("Base color", *edit.base_color);
    else if (obj.is_mesh()) ImGui::TextDisabled("Base color   /   Original");
    else {
        ImGui::ColorButton("##source", {base.x,base.y,base.z,1}, ImGuiColorEditFlags_NoDragDrop);
        ImGui::SameLine();
        ImGui::TextDisabled("Base color");
    }
    auto scalar = [&](const char* label, std::optional<float>& channel, float original) {
        ImGui::PushID(label);
        override_toggle("##override", channel, obj.is_mesh() ? 0.5f : original);
        if (channel) ImGui::SliderFloat(label, &*channel, 0, 1, "%.2f", clamp_input);
        else if (obj.is_mesh()) ImGui::TextDisabled("%s   /   Original", label);
        else ImGui::TextDisabled("%s   /   %.2f", label, original);
        ImGui::PopID();
    };
    scalar("Roughness", edit.roughness, obj.solid.roughness);
    scalar("Metallic", edit.metallic, obj.solid.metallic);
    ImGui::PopItemWidth();
    ImGui::BeginDisabled(edit.empty());
    if (ImGui::Button("Restore original material", {-1,0})) edit = {};
    ImGui::EndDisabled();
    if (!(edit == before)) world.set_material_override(obj.id(), edit);
}

void light_fields(scene& world, const scene_object& obj) {
    if (!ImGui::CollapsingHeader("Sphere light", ImGuiTreeNodeFlags_DefaultOpen)) return;
    auto light = obj.light();
    bool changed = edit_rgb("Color", light.color);
    changed |= ImGui::DragFloat("Intensity", &light.intensity, 0.05f, 0, 1024, "%.2f", clamp_input);
    changed |= ImGui::DragFloat("Radius", &light.radius, 0.005f, 0.001f, 1000, "%.3f", clamp_input);
    ImGui::SetItemTooltip("Local radius, multiplied by world scale");
    if (changed) world.set_light(obj.id(), light);
}
}

void draw_inspector_panel(scene& world, const scene_object* selected) {
    const auto size = ImGui::GetIO().DisplaySize;
    ImGui::SetNextWindowPos({size.x - 16,16}, ImGuiCond_FirstUseEver, {1,0});
    ImGui::SetNextWindowSize({340, std::clamp(size.y - 32, 180.f, 480.f)}, ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowCollapsed(size.x < 960 && size.y < 440, ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Inspector")) {
        if (!selected) ImGui::TextDisabled("Select an object in Hierarchy");
        else {
            // 不同对象的输入框和拖动状态相互独立。
            const auto key = std::to_string(selected->id());
            ImGui::PushID(key.c_str());
            identity_fields(world, *selected);
            transform_fields(world, *selected);
            if (selected->is_light()) light_fields(world, *selected);
            else material_fields(world, *selected);
            ImGui::PopID();
        }
    }
    ImGui::End();
}
