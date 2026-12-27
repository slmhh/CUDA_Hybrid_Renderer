#pragma once

#include "gl_hdr_framebuffer.hpp"
#include "gl_mesh.hpp"
#include "gl_program.hpp"
#include "gl_texture_2d.hpp"
#include "../../scene/scene_object.hpp"
#include "../../scene/scene_camera.hpp"
#include "../../loading/obj_loader.hpp"
#include "../../gpu/texture_cache.hpp"
#include <vector>
#include <memory>
#include <unordered_map>

// 每帧传入的相机和模型状态，由应用层处理输入后计算。
struct raster_frame {
    const scene_frame& scene;
    int debug_mode;
};

struct raster_stats {
    std::size_t mesh_instances = 0;
    std::size_t triangles = 0;
    bool light_drawn = false;
    unsigned draw_calls = 0;
};

// 按资源 ID 持有导入网格、共享的地面和球体网格，以及离屏 HDR 目标。
// 创建和析构时需要有效的 GL 上下文，initialize 成功后才能绘制。
class raster_renderer {
    struct material_slot {
        std::array<float, 3> color{0.8f, 0.8f, 0.8f};
        float roughness = 0.6f;
        float metallic = 0.0f;
        GLuint maps[3]{}; // 借用缓存持有的 OpenGL 纹理名称
    };
    struct material_range { std::size_t first, count, slot; };
    struct uniforms {
        GLint model, view, projection, eye, debug;
        GLint light_position, light_intensity, light_radius, emitter, ambient;
        GLint mask, color, roughness, metallic;
        GLint base_map, rough_map, metal_map;
    } u_;
    gl_program program_;
    gl_hdr_framebuffer target_;
    struct uploaded_mesh {
        gl_mesh geometry;
        std::vector<material_range> ranges;
        uploaded_mesh(const std::vector<gl_vertex>& v, const std::vector<unsigned int>& i)
            : geometry(v.data(),v.size(),i.data(),i.size()) {}
    };
    gl_mesh ground_, sphere_;
    texture_cache<gl_texture_2d> colors_, scalars_;
    std::vector<material_slot> slots_;
    std::unordered_map<mesh_id, std::unique_ptr<uploaded_mesh>> meshes_;

public:
    raster_renderer();
    std::size_t texture_count() const { return colors_.size() + scalars_.size(); }
    bool initialize(const std::string& shader_dir,
                    const std::vector<obj_material>& materials);
    bool upload_mesh(mesh_id id, const std::vector<gl_vertex>& vertices,
                     const std::vector<unsigned int>& indices, const std::vector<int>& face_ids);
    bool draw(const raster_frame& frame, const std::vector<scene_object>& objects,raster_stats& stats);
    // 只在当前渲染目标存活时借用，交给显示阶段采样。
    GLuint color_texture() const { return target_.color_texture(); }
};
