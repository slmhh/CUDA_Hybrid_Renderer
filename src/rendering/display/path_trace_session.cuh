#pragma once

#include "../path_tracer/path_trace_cache.hpp"
#include "../path_tracer/preview_camera.cuh"
#include "host_image_presenter.cuh"
#include "../path_tracer/renderer.cuh"
#include "../../scene/trace_scene.cuh"
#include <algorithm>
#include <cstdio>
#include <chrono>

// 实时预览的 CUDA 调度器，场景和显示纹理的生命周期与缓存一致
class path_trace_session {
    trace_scene scene_;
    path_trace_cache cache_;
    device_framebuffer frame_;
    host_image_presenter presenter_;
    cuda_timer timer_;
    double start_ = 0.0;

public:
    path_trace_session(const mesh_library& resources,
                       const scene& world)
        : scene_(resources,world){}

    const gl_image_texture& image() const {
        return presenter_.image();
    }
    int shape_count() const { return scene_.view().count; }
    void invalidate_image(){
        cache_.invalidate_image();
    }
    double profile_start() const {
        return start_;
    }

    // 返回失败时由应用层恢复 Benchmark 设置并切换回光栅化
    bool update(const trace_request& request,
                path_trace_profile* profile,std::string& error){
        error.clear();
        const auto action = cache_.decide(request,profile != nullptr);
        if(action == trace_action::reuse){
            return true;
        }
        cache_.invalidate_image();
        if(action == trace_action::rebuild){
            if(!scene_.rebuild(request.frame.light,error)){
                cache_.invalidate_scene();
                error = "Scene rebuild: " + error;
                return false;
            }
            cache_.scene_uploaded(request.frame);

            std::printf(
                "CUDA scene revision uploaded: %llu\n",
                static_cast<unsigned long long>(
                    request.frame.scene_revision
                )
            );
        }
        else if(action == trace_action::update_materials){
            if(!scene_.update_materials(error)){
                error = "Material upload: " + error;
                return false;
            }
            cache_.scene_uploaded(request.frame);
        }
        if(profile){
            *profile = {};
            glFinish();
            start_ = glfwGetTime();
        }

        if(!render(request,profile,error)){
            return false;
        }
        cache_.image_uploaded(request);
        return true;
    }

private:
    // 保持窗口宽高比和原有分辨率上限
    bool render(const trace_request& request,path_trace_profile* profile,std::string& error){
        const auto& settings = request.settings;
        camera cam;
        if(!make_preview_camera(request.frame.camera,settings,cam)){
            error = "Invalid CUDA preview camera or settings.";
            return false;
        }

        using clock = std::chrono::steady_clock;
        const auto start = profile ? clock::now() : clock::time_point{};
        const double call_start = profile ? glfwGetTime() : 0.0;
        if(!render_path_trace(cam,scene_.view(),scene_.light(),2026ULL,frame_,error,
                               profile ? &timer_ : nullptr,
                               profile ? &profile->kernel_ms : nullptr)){
            return false;
        }
        if(profile){
            profile->render_cpu_ms = (glfwGetTime() - call_start) * 1000.0;
            profile->steady_ms = std::chrono::duration<double, std::milli>(clock::now() - start).count();
        }
        if(!presenter_.upload(frame_,error,profile)){
            return false;
        }
        if(!profile){
            std::printf("CUDA rendered: %d x %d,%d spp,depth %d,scale %.0f%%\n",
                        cam.image_width,cam.image_height,settings.spp,
                        settings.max_depth,100.0 * cam.image_width / request.frame.camera.width);
        }
        return true;
    }
};
