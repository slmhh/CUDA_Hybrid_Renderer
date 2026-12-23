#include "raster_renderer.hpp"
#include "gl_primitives.hpp"

namespace {
    void set_vec(GLint location,const math3d::vec3& v){
        glUniform3f(location,v.x,v.y,v.z);
    }

    void set_matrix(GLint location,const math3d::mat4& m){
        glUniformMatrix4fv(location,1,GL_FALSE,&m.m[0][0]);
    }
}

raster_renderer::raster_renderer(const std::vector<gl_vertex>& vertices,
                                 const std::vector<unsigned int>& indices)
    : model_(vertices.data(),vertices.size(),indices.data(),indices.size()),
      ground_(make_gl_plane()),sphere_(make_gl_uv_sphere()){}

bool raster_renderer::initialize(const std::string& shader_dir,
                                 const raster_lighting& lighting,
                                 const std::vector<obj_material>& materials,
                                 const std::vector<int>& face_ids){
    if(glGetError() != GL_NO_ERROR || face_ids.size() != model_.triangle_count()){
        std::fprintf(stderr,"Mesh upload failed or material count mismatch.\n");
        return false;
    }

    // 每个 MTL 材质占一个槽位，最后一个留给没有 usemtl 的三角形。
    std::vector<material_slot> slots(materials.size() + 1);
    for(std::size_t i = 0;i < materials.size();i++){
        const auto& mat = materials[i];
        auto& slot = slots[i];
        slot.color = mat.base_color;
        slot.roughness = mat.roughness;
        slot.metallic = mat.metallic;
        auto upload = [&](int unit,const auto& image,gl_texture_type type){
            return !image || slot.maps[unit].upload(*image,type);
        };
        if(!upload(0,mat.base_image,gl_texture_type::BASE_COLOR) ||
            !upload(1,mat.roughness_image,gl_texture_type::ROUGHNESS) ||
            !upload(2,mat.metallic_image,gl_texture_type::METALLIC)){
            std::fprintf(stderr,"Texture upload failed for material %zu\n",i);
            return false;
        }
    }

    // 保持原面顺序，只合并连续的同材质三角形
    std::vector<material_range> ranges;
    for(std::size_t face = 0;face < face_ids.size();++face){
        const int id = face_ids[face];
        const auto slot = id >= 0 && static_cast<std::size_t>(id) < materials.size()
            ? static_cast<std::size_t>(id) : materials.size();
        if(ranges.empty() || ranges.back().slot != slot){
            ranges.push_back({3 * face,0,slot});
        }
        ranges.back().count += 3;
    }

    if(!program_.load(shader_dir + "/pbr.vert",shader_dir + "/pbr.frag",{
        {"u_model",u_.model},{"u_view",u_.view},{"u_projection",u_.projection},
        {"u_camera_position",u_.eye},{"u_debug_mode",u_.debug},
        {"u_light_direction",u_.direction},{"u_light_color",u_.light},
        {"u_ambient_color",u_.ambient},{"u_texture_mask",u_.mask},
        {"u_base_color",u_.color},{"u_roughness",u_.roughness},{"u_metallic",u_.metallic},
        {"u_base_color_texture",u_.base_map},{"u_roughness_texture",u_.rough_map},
        {"u_metallic_texture",u_.metal_map}
    })){
        return false;
    }
    glUseProgram(program_.id());
    glUniform1i(u_.base_map,0);
    glUniform1i(u_.rough_map,1);
    glUniform1i(u_.metal_map,2);
    set_vec(u_.direction,lighting.direction);
    set_vec(u_.light,lighting.color);
    set_vec(u_.ambient,lighting.ambient);
    glUseProgram(0);
    slots_ = std::move(slots);
    ranges_ = std::move(ranges);
    return glGetError() == GL_NO_ERROR;
}

bool raster_renderer::draw(const raster_frame& frame,const std::vector<solid_object>& objects,
                           raster_stats& stats){
    stats = {};
    if(!program_.id() || !target_.resize(frame.width,frame.height)){
        return false;
    }
    target_.bind();
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);
    glFrontFace(GL_CCW);
    // 背景 alpha 为 0，后处理阶段据此保留窗口背景色
    glClearColor(0,0,0,0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glUseProgram(program_.id());
    glUniform1i(u_.debug,frame.debug_mode);
    set_vec(u_.eye,frame.eye);
    set_matrix(u_.model,frame.model);
    set_matrix(u_.view,frame.view);
    set_matrix(u_.projection,frame.projection);

    for(const auto& range : ranges_){
        const auto& slot = slots_[range.slot];
        int mask = 0;
        for(int unit = 0;unit < 3;unit++){
            const auto texture = slot.maps[unit].id();
            glActiveTexture(GL_TEXTURE0 + unit);
            glBindTexture(GL_TEXTURE_2D,texture);
            if(texture){
                mask |= 1 << unit;
            }
        }
        glUniform1i(u_.mask,mask);
        glUniform3fv(u_.color,1,slot.color.data());
        glUniform1f(u_.roughness,slot.roughness);
        glUniform1f(u_.metallic,slot.metallic);
        model_.draw_range(range.first,range.count);
        stats.triangles += range.count / 3;
        stats.draw_calls++;
    }
    glActiveTexture(GL_TEXTURE0);
    glUniform1i(u_.mask,0);
    for(const auto& obj : objects){
        const gl_mesh& geometry = obj.type == solid_type::plane ? ground_ : sphere_;
        set_matrix(u_.model,math3d::translate(obj.position) * math3d::scale(obj.scale));
        set_vec(u_.color,obj.base_color);
        glUniform1f(u_.roughness,obj.roughness);
        glUniform1f(u_.metallic,obj.metallic);
        geometry.draw();
        stats.triangles += geometry.triangle_count();
        stats.draw_calls++;
    }
    gl_hdr_framebuffer::unbind();
    return true;
}
