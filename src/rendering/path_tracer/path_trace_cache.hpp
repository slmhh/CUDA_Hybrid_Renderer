#pragma once

#include "../../scene/scene_camera.hpp"
#include "../render_settings.hpp"
#include <cstdint>

// 记录实际用于生成射线的输入。曝光与色调映射只影响显示，不属于路径追踪输入。
struct trace_request {
    scene_frame frame;
    path_trace_settings settings;
};

enum class trace_action {
    rebuild,
    update_materials,
    render,
    reuse
};

// 一个缓存对应一组固定的模型资产、地面、球体和光源
class path_trace_cache {
    bool scene_ready_ = false;
    bool image_ready_ = false;
    std::uint64_t uploaded_scene_revision_ = 0;
    std::uint64_t uploaded_geometry_revision_ = 0;
    trace_request image_{};

    static bool same_point(const math3d::vec3& a, const math3d::vec3& b){
        return a.x == b.x && a.y == b.y && a.z == b.z;
    }

public:
    // 根据场景版本和渲染参数决定本帧操作
    trace_action decide(
        const trace_request& request,
        bool force_render = false
    ) const {
        // ================= 第一层：场景缓存 =================
        if(!scene_ready_ ||
            uploaded_geometry_revision_ != request.frame.geometry_revision){
            return trace_action::rebuild;
        }

        if(uploaded_scene_revision_ != request.frame.scene_revision){
            return trace_action::update_materials;
        }

        // ================= 第二层：图像缓存 =================
        const auto& old = image_.frame.camera;
        const auto& next = request.frame.camera;
        if(force_render ||
            !image_ready_ ||
            !same_point(old.eye, next.eye) ||
            !same_point(old.target, next.target) ||
            !same_point(old.up, next.up) ||
            old.lens.fov_degrees != next.lens.fov_degrees ||
            old.lens.near_plane != next.lens.near_plane ||
            old.lens.far_plane != next.lens.far_plane ||
            old.width != next.width || old.height != next.height ||
            image_.settings.spp != request.settings.spp ||
            image_.settings.max_depth != request.settings.max_depth ||
            image_.settings.resolution_scale != request.settings.resolution_scale){
            return trace_action::render;
        }

        // ================= 第三层：完全复用 =================
        return trace_action::reuse;
    }

    void invalidate_image(){
        image_ready_ = false;
    }

    // 场景上传成功后提交
    void scene_uploaded(const scene_frame& frame){
        scene_ready_ = true;
        uploaded_scene_revision_ = frame.scene_revision;
        uploaded_geometry_revision_ = frame.geometry_revision;

        invalidate_image();
    }

    void invalidate_scene() noexcept {
        scene_ready_ = false;
        image_ready_ = false;
    }

    // 只有 CUDA 渲染、下载和 GL 上传全部成功后才提交
    void image_uploaded(const trace_request& request){
        image_ = request;
        image_ready_ = true;
    }
};
