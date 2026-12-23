#pragma once

#include "gl_hdr_framebuffer.hpp"
#include "gl_mesh.hpp"
#include "gl_program.hpp"
#include "gl_texture_2d.hpp"
#include "../../scene/solid_object.hpp"
#include "../../loading/obj_loader.hpp"
#include <vector>

struct raster_lighting {
    math3d::vec3 direction, color, ambient;
};

// 每帧传入的相机和模型状态，由应用层处理输入后计算。
struct raster_frame {
    int width, height;
    math3d::mat4 model, view, projection;
    math3d::vec3 eye;
    int debug_mode;
};

struct raster_stats {
    std::size_t triangles = 0;
    unsigned draw_calls = 0;
};

// 持有一个导入模型、共享的地面和球体网格，以及离屏 HDR 目标。
// 创建和析构时需要有效的 GL 上下文，initialize 成功后才能绘制。
class raster_renderer {
    struct material_slot {
        std::array<float, 3> color{0.8f, 0.8f, 0.8f};
        float roughness = 0.6f;
        float metallic = 0.0f;
        gl_texture_2d maps[3];
    };
    struct material_range { std::size_t first, count, slot; };
    struct uniforms {
        GLint model, view, projection, eye, debug;
        GLint direction, light, ambient;
        GLint mask, color, roughness, metallic;
        GLint base_map, rough_map, metal_map;
    } u_;
    gl_program program_;
    gl_hdr_framebuffer target_;
    gl_mesh model_, ground_, sphere_;
    std::vector<material_slot> slots_;
    std::vector<material_range> ranges_;

public:
    raster_renderer(const std::vector<gl_vertex>& vertices,
                    const std::vector<unsigned int>& indices);
    bool initialize(const std::string& shader_dir, const raster_lighting& lighting,
                    const std::vector<obj_material>& materials, const std::vector<int>& face_ids);
    bool draw(const raster_frame& frame, const std::vector<solid_object>& objects,
              raster_stats& stats);
    // 只在当前渲染目标存活时借用，交给显示阶段采样。
    GLuint color_texture() const { return target_.color_texture(); }
};
