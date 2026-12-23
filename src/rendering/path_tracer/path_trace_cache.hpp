#pragma once

#include "../../core/math3d.hpp"
#include "../render_settings.hpp"

// 记录实际用于生成射线的输入。曝光与色调映射只影响显示，不属于路径追踪输入。
struct trace_request {
    math3d::vec3 eye, target;
    float fov_degrees;
    int width, height;
    path_trace_settings settings;
};

enum class trace_action {
    rebuild,
    render,
    reuse
};

// 一个缓存对应一组固定的模型资产、地面、球体和光源
class path_trace_cache {
    bool scene_ready_ = false;
    bool image_ready_ = false;
    math3d::mat4 model_{};
    trace_request image_{};

    static bool same_model(const math3d::mat4& a, const math3d::mat4& b){
        for (int col = 0;col < 4;col++){
            for (int row = 0;row < 4;row++){
                if(a.m[col][row] != b.m[col][row]){
                    return false;
                }
            }
        }
        return true;
    }
    static bool same_point(const math3d::vec3& a, const math3d::vec3& b){
        return a.x == b.x && a.y == b.y && a.z == b.z;
    }

public:
    // 性能测量每帧都要真正提交 CUDA 工作，但不会强制重建未变化的 BVH。
    trace_action decide(const math3d::mat4& model, const trace_request& request,
                        bool force_render = false) const {
        if(!scene_ready_ || !same_model(model_, model)){
            return trace_action::rebuild;
        }
        if(force_render || !image_ready_ ||
            !same_point(image_.eye, request.eye) || !same_point(image_.target, request.target) ||
            image_.fov_degrees != request.fov_degrees ||
            image_.width != request.width || image_.height != request.height ||
            image_.settings.spp != request.settings.spp ||
            image_.settings.max_depth != request.settings.max_depth ||
            image_.settings.resolution_scale != request.settings.resolution_scale){
            return trace_action::render;
        }
        return trace_action::reuse;
    }

    void invalidate_image(){
        image_ready_ = false;
    }

    // 场景上传成功后提交
    void scene_uploaded(const math3d::mat4& model){
        model_ = model;
        scene_ready_ = true;
        invalidate_image();
    }

    // 只有 CUDA 渲染、下载和 GL 上传全部成功后才提交
    void image_uploaded(const trace_request& request){
        image_ = request;
        image_ready_ = true;
    }
};
