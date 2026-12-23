#pragma once

#include "../rasterizer/gl_program.hpp"
#include "../rasterizer/gl_vertex_array.hpp"

// 视口以帧缓冲像素为单位。离线预览可指定居中的等比例显示区域。
struct display_viewport {
    int x, y, width, height;
};

struct display_settings {
    float exposure_ev = 0.0f;
    bool tone_mapping = true;
    bool flip_y = false;  // CUDA 顶行在前，OpenGL 渲染目标底行在前
    int debug_mode = 0;   // 0 光照，1 基础色，2 粗糙度，3 金属度
};

// 窗口创建后构造，窗口销毁前释放。只借用输入纹理，不接管其生命周期。
class post_process_pass {
    gl_program program_;
    gl_vertex_array fullscreen_;
    GLint sampler_, exposure_, tone_, flip_, debug_;
public:
    bool initialize(const std::string& shader_dir);
    void draw(GLuint hdr, display_viewport viewport, const display_settings& settings) const;
};
