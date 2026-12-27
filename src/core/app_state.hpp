#pragma once

#include "input.hpp"
#include "../scene/scene_camera.hpp"
#include "render_benchmark.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>

enum class render_mode {
    rasterization,
    path_tracing
};

// 单帧决策不跨帧保存，避免 P 键触发的单次测量延续到下一帧
enum class frame_action {
    draw,
    profile,
    cancelled,
    quit
};

// 统一管理应用状态
struct app_state {
    render_mode mode = render_mode::rasterization;
    path_trace_settings cuda_settings{};
    bool vsync_enabled = true;
    float exposure_ev = 0.0f;
    bool tone_mapping_enabled = true;
    int debug_mode = 0;

    bool use_cuda() const {
        return mode == render_mode::path_tracing;
    }
    bool benchmarking() const {
        return benchmark_.running();
    }
    const char* mode_name() const {
        return use_cuda() ? "CUDA Path Tracing" : "OpenGL Rasterization";
    }
    const char* debug_name() const {
        static constexpr const char* names[] = {
            "Cook-Torrance GGX","Base Color","Roughness","Metallic"
        };
        return names[debug_mode];
    }

    // 只消费输入快照，不访问 GLFW。平移使用逻辑窗口高度，测试使用实际像素尺寸
    frame_action update(const input_frame& frame,
                        float dt,
                        scene_camera& cam,
                        int window_height,
                        int width,
                        int height){
        if(frame.is_key_down(key_code::ESCAPE) || frame.was_key_pressed(key_code::ESCAPE)){
            if(benchmarking()){
                restore();
            }
            return frame_action::quit;
        }
        const bool toggle = frame.was_key_pressed(key_code::B);
        if(benchmarking() && (toggle || benchmark_.window_changed(width,height))){
            std::puts(toggle ? "Benchmark cancelled." : "Benchmark cancelled: window size changed.");
            restore();
            return frame_action::cancelled;
        }
        if(toggle && !use_cuda()){
            std::puts("Switch to CUDA mode before benchmarking.");
        }
        else if(toggle && width > 0 && height > 0){
            benchmark_.start(cuda_settings,vsync_enabled,width,height);
            vsync_enabled = false;
        }
        // 测量期间冻结普通输入，避免相机、模型或质量参数变化污染结果。
        if(benchmarking()){
            cuda_settings = benchmark_.settings();
            return frame_action::profile;
        }
        if(frame.was_key_pressed(key_code::M)){
            mode = use_cuda() ? render_mode::rasterization : render_mode::path_tracing;
            std::printf("Render mode: %s\n",mode_name());
        }
        if(use_cuda()){
            adjust_quality(frame);
        }
        else if(frame.was_mouse_pressed(mouse_button::MIDDLE)){
            debug_mode = (debug_mode + 1) % 4;
            std::printf("Debug mode: %s\n",debug_name());
        }
        if(frame.was_key_pressed(key_code::V)){
            vsync_enabled = !vsync_enabled;
            std::printf("VSync: %s\n",vsync_enabled ? "ON" : "OFF");
        }
        adjust_view(frame,dt,cam,window_height);
        return use_cuda() && frame.was_key_pressed(key_code::P)
             ? frame_action::profile : frame_action::draw;
    }

    // 每次交换缓冲后提交一次
    bool submit_sample(const path_trace_profile& profile,int width,int height){
        benchmark_.submit(profile,width,height);
        if(!benchmark_.finished()){
            return false;
        }
        benchmark_.print_report();
        restore();
        return true;
    }

    void cuda_failed(){
        if(benchmarking()){
            std::fprintf(stderr,"Benchmark aborted due to CUDA failure.\n");
            restore();
        }
        mode = render_mode::rasterization;
    }

private:
    render_benchmark benchmark_;

    // 正常结束、取消和异常退出共享同一份设置快照。
    void restore(){
        cuda_settings = benchmark_.saved_settings();
        vsync_enabled = benchmark_.saved_vsync();
        benchmark_.reset();
    }

    void adjust_quality(const input_frame& frame){
        auto& q = cuda_settings;
        const auto old = q;
        if(frame.was_key_pressed(key_code::NUM_1)){
            q.spp = std::max(1,q.spp / 2);
        }
        if(frame.was_key_pressed(key_code::NUM_2)){
            q.spp = std::min(1024,q.spp * 2);
        }
        if(frame.was_key_pressed(key_code::NUM_3)){
            q.max_depth = std::max(1,q.max_depth - 1);
        }
        if(frame.was_key_pressed(key_code::NUM_4)){
            q.max_depth = std::min(32,q.max_depth + 1);
        }
        if(frame.was_key_pressed(key_code::NUM_5)){
            q.resolution_scale = std::max(0.25f,q.resolution_scale - 0.25f);
        }
        if(frame.was_key_pressed(key_code::NUM_6)){
            q.resolution_scale = std::min(1.0f,q.resolution_scale + 0.25f);
        }
        if(frame.was_key_pressed(key_code::NUM_0)){
            q = {};
        }
        if(old.spp != q.spp || old.max_depth != q.max_depth || old.resolution_scale != q.resolution_scale){
            std::printf("CUDA settings: %d spp,depth %d,scale %.0f%%\n",
                        q.spp,q.max_depth,q.resolution_scale * 100.0f);
        }
    }

    void adjust_view(const input_frame& frame,float dt,scene_camera& cam,int window_height){
        auto down = [&](key_code key){
            return frame.is_key_down(key);
        };
        if(down(key_code::UP)){
            exposure_ev += 1.5f * dt;
        }
        if(down(key_code::DOWN)){
            exposure_ev -= 1.5f * dt;
        }
        exposure_ev = std::clamp(exposure_ev,-6.0f,6.0f);
        if(frame.was_key_pressed(key_code::T)){
            tone_mapping_enabled = !tone_mapping_enabled;
            std::printf("Tone Mapping: %s,EV: %.2f\n",tone_mapping_enabled ? "ON" : "OFF",exposure_ev);
        }
        if(frame.was_key_pressed(key_code::R)){
            cam.reset();
            exposure_ev = 0.0f;
            tone_mapping_enabled = true;
            return;
        }

        // Z/X 只改变镜头视角，滚轮仍然改变相机到目标的距离。
        const int zoom = down(key_code::X) - down(key_code::Z);
        if(zoom){
            auto lens = cam.lens();
            lens.fov_degrees = std::clamp(lens.fov_degrees + zoom * 30.0f * dt, 10.0f, 120.0f);
            cam.set_lens(lens);
        }
        // 忽略刚按下鼠标的那一帧，防止按下前的光标位移导致相机跳变
        const float dx = static_cast<float>(frame.cursor_dx);
        const float dy = static_cast<float>(frame.cursor_dy);
        auto dragging = [&](mouse_button b){
            return frame.is_mouse_down(b) && !frame.was_mouse_pressed(b);
        };
        if(dragging(mouse_button::LEFT)){
            cam.rotate(dx,dy);
        }
        else if(dragging(mouse_button::RIGHT)){
            cam.pan(dx,dy,window_height);
        }
        if(frame.scroll_dy != 0.0){
            cam.dolly(static_cast<float>(frame.scroll_dy));
        }
    }
};
