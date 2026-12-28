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

raster_renderer::raster_renderer()
    : ground_(make_gl_plane()),sphere_(make_gl_uv_sphere()){}

bool raster_renderer::initialize(const std::string& shader_dir,
                                 const std::vector<obj_material>& materials){
    // 每个 MTL 材质占一个槽位，最后一个留给没有 usemtl 的三角形。
    std::vector<material_slot> slots(materials.size() + 1);
    // 一张图用作颜色时为 sRGB，粗糙度和金属度都只读取线性 R 通道。
    texture_cache<gl_texture_2d> colors, scalars;
    for(std::size_t i = 0;i < materials.size();i++){
        const auto& mat = materials[i];
        auto& slot = slots[i];
        slot.color = mat.base_color;
        slot.roughness = mat.roughness;
        slot.metallic = mat.metallic;
        auto upload = [&](int unit,const auto& image,gl_texture_type type){
            if(!image) return true;
            const bool srgb = type == gl_texture_type::BASE_COLOR;
            auto& cache = srgb ? colors : scalars;
            const auto* owner = cache.acquire(image,srgb ? colors_ : scalars_,
                [&](gl_texture_2d& texture){ return texture.upload(*image,type); });
            if(!owner) return false;
            slot.maps[unit] = owner->id();
            return true;
        };
        if(!upload(0,mat.base_image,gl_texture_type::BASE_COLOR) ||
            !upload(1,mat.roughness_image,gl_texture_type::ROUGHNESS) ||
            !upload(2,mat.metallic_image,gl_texture_type::METALLIC)){
            std::fprintf(stderr,"Texture upload failed for material %zu\n",i);
            return false;
        }
    }

    if(!program_.load(shader_dir + "/pbr.vert",shader_dir + "/pbr.frag",{
        {"u_model",u_.model},{"u_view",u_.view},{"u_projection",u_.projection},
        {"u_camera_position",u_.eye},{"u_debug_mode",u_.debug},
        {"u_light_position",u_.light_position},{"u_light_intensity",u_.light_intensity},
        {"u_light_radius",u_.light_radius},{"u_emitter",u_.emitter},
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
    glUseProgram(0);
    if(glGetError() != GL_NO_ERROR) return false;
    colors_ = std::move(colors);
    scalars_ = std::move(scalars);
    slots_ = std::move(slots);
    return true;
}

bool raster_renderer::upload_mesh(mesh_id id, const std::vector<gl_vertex>& vertices,
                                  const std::vector<unsigned int>& indices,
                                  const std::vector<int>& face_ids){
    if(!id || meshes_.count(id) || slots_.empty() || vertices.empty() ||
       indices.empty() || indices.size() % 3 || face_ids.size() != indices.size() / 3){
        return false;
    }
    auto resource = std::make_unique<uploaded_mesh>(vertices,indices);
    if(glGetError() != GL_NO_ERROR) return false;
    // 保持原面顺序，只合并连续的同材质三角形
    std::vector<material_range> ranges;
    for(std::size_t face = 0;face < face_ids.size();++face){
        const int material_id = face_ids[face];
        const auto slot = material_id >= 0 && static_cast<std::size_t>(material_id) < slots_.size() - 1
            ? static_cast<std::size_t>(material_id) : slots_.size() - 1;
        if(ranges.empty() || ranges.back().slot != slot){
            ranges.push_back({3 * face,0,slot});
        }
        ranges.back().count += 3;
    }

    resource->ranges = std::move(ranges);
    meshes_.emplace(id,std::move(resource));
    return true;
}

bool raster_renderer::draw(
    const raster_frame& frame,
    const scene& world,
    raster_stats& stats
){
    stats = {};
    const auto& camera = frame.scene.camera;
    if(!program_.id() || !target_.resize(camera.width,camera.height)){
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
    set_vec(u_.eye,camera.eye);
    set_vec(u_.ambient,frame.scene.raster_ambient);
    const auto& light = frame.scene.light;
    set_vec(u_.light_position,light.center);
    set_vec(u_.light_intensity,light.point_intensity());
    glUniform1f(u_.light_radius,light.radius);
    glUniform1i(u_.emitter,0);
    set_matrix(u_.view,camera.view());
    set_matrix(u_.projection,camera.projection());

    // 每个实例只切换世界矩阵，共用对应资源的 VAO、VBO、EBO 和材质。
    for(const auto& object : world.objects()){
        if(!object.is_mesh() || !object.is_renderable()) continue;
        const auto it = meshes_.find(object.mesh_resource());
        if(it == meshes_.end()){
            std::fprintf(stderr,"Unknown mesh resource: %s\n",object.name.c_str());
            gl_hdr_framebuffer::unbind();
            return false;
        }
        const auto& resource = *it->second;
        ++stats.mesh_instances;
        set_matrix(u_.model,object.world_matrix());
        const auto edit = world.materials().get(object.id());
        for(const auto& range : resource.ranges){
            // 只覆盖本次绘制使用的副本，保留未编辑通道的纹理。
            auto slot = slots_[range.slot];
            if(edit.base_color){
                const auto& rgb = *edit.base_color;
                slot.color = {rgb.x,rgb.y,rgb.z};
                slot.maps[0] = 0;
            }
            if(edit.roughness){ slot.roughness = *edit.roughness; slot.maps[1] = 0; }
            if(edit.metallic){ slot.metallic = *edit.metallic; slot.maps[2] = 0; }
            int mask = 0;
            for(int unit = 0;unit < 3;unit++){
                const auto texture = slot.maps[unit];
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
            resource.geometry.draw_range(range.first,range.count);
            stats.triangles += range.count / 3;
            stats.draw_calls++;
        }
    }
    glActiveTexture(GL_TEXTURE0);
    glUniform1i(u_.mask,0);
    for(const scene_object& object : world.objects()){
        if(!object.is_solid() || !object.is_renderable()){
            continue;
        }

        auto solid = object.solid;
        const auto edit = world.materials().get(object.id());
        solid.base_color = edit.base_color.value_or(solid.base_color);
        solid.roughness = edit.roughness.value_or(solid.roughness);
        solid.metallic = edit.metallic.value_or(solid.metallic);

        const gl_mesh& geometry = solid.type == solid_type::plane ? ground_ : sphere_;

        set_matrix(u_.model,object.world_matrix());
        set_vec(u_.color,solid.base_color);

        glUniform1f(u_.roughness,solid.roughness);
        glUniform1f(u_.metallic,solid.metallic);

        geometry.draw();

        stats.triangles += geometry.triangle_count();

        ++stats.draw_calls;
    }
    // 显示与 CUDA 发光球同位置、同尺寸的球面，颜色直接输出线性辐亮度。
    if(light.enabled()){
        const float r = light.radius;
        set_matrix(u_.model,math3d::translate(light.center) * math3d::scale({r,r,r}));
        set_vec(u_.color,light.emission);
        glUniform1i(u_.emitter,1);
        sphere_.draw();
        stats.light_drawn = true;
        stats.triangles += sphere_.triangle_count();
        ++stats.draw_calls;
    }
    gl_hdr_framebuffer::unbind();
    return true;
}
