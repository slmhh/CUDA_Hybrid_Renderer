#pragma once

#include "scene_transform.cuh"
#include "scene_builder.cuh"
#include "scene.hpp"
#include "mesh_library.cuh"
#include "../loading/material_converter.cuh"
#include "../gpu/cuda/device_scene.cuh"
#include "../rendering/path_tracer/light.cuh"
#include <cstdio>

// 借用固定的 CPU 网格、材质表和物体列表。首次进入 CUDA 时才上传纹理。
// gpu_ 最后声明，确保材质借用的显存比场景活得更久。
class trace_scene {
    const mesh_library& resources_;
    const scene& world_;
    sphere_light light_;
    obj_material_texture_set textures_{0};
    std::vector<material> materials_;
    bool materials_ready_ = false;
    // BVH 构建会重排图元。绑定只记录稳定的对象 ID 和材质槽，不依赖图元顺序。
    struct binding { object_id owner; int source; int slot; };
    std::vector<binding> bindings_;
    std::vector<material> table_;
    device_scene gpu_;

    material resolve(const scene_object& obj, int source) const {
        // 每次从原材质开始，撤销覆盖时能恢复贴图指针。
        material mat = source >= 0 ? materials_[source] : make_pbr_material(color(0.8f,0.8f,0.8f));
        if(source < 0) mat.roughness = 0.6f;
        if(obj.is_solid()){
            const auto& rgb = obj.solid.base_color;
            mat.albedo = color(rgb.x,rgb.y,rgb.z);
            mat.roughness = obj.solid.roughness;
            mat.metallic = obj.solid.metallic;
        }
        const auto edit = world_.materials().get(obj.id());
        if(edit.base_color){
            const auto& rgb = *edit.base_color;
            mat.albedo = color(rgb.x,rgb.y,rgb.z);
            mat.use_image_texture = false;
            mat.image_pixels = nullptr;
        }
        if(edit.roughness){
            mat.roughness = *edit.roughness;
            mat.roughness_pixels = nullptr;
        }
        if(edit.metallic){
            mat.metallic = *edit.metallic;
            mat.metallic_pixels = nullptr;
        }
        return mat;
    }

public:
    trace_scene(const mesh_library& resources,
                const scene& world)
        : resources_(resources),world_(world){}

    hittable_list view() const { return gpu_.view(); }
    const sphere_light& light() const { return light_; }

    // 只遍历材质槽。发光球没有编辑绑定，保留原值。
    bool update_materials(std::string& error){
        for(const auto& b : bindings_){
            const auto* obj = world_.find(b.owner);
            if(!obj){
                error = "Missing material owner.";
                return false;
            }
            table_[b.slot] = resolve(*obj,b.source);
        }
        return gpu_.update_materials(table_,error);
    }

    // 模型移动时只重建世界空间几何和 BVH。纹理和材质在各次重建间复用。
    bool rebuild(const world_sphere_light& source, std::string& error_message){
        if(!materials_ready_){
            if(!upload_obj_material_textures(resources_.materials(),textures_,error_message) ||
                !convert_obj_materials(resources_.materials(),textures_,materials_,error_message)){
                textures_.release();
                materials_.clear();
                return false;
            }
            materials_ready_ = true;
            std::printf("CUDA material textures: %zu\n", textures_.cache.size());
        }

        // ================= 创建 CPU 场景 =================

        scene_builder scene;

        std::vector<binding> bindings;
        auto register_slot = [&](const scene_object& obj, int source){
            const int slot = scene.add_material(resolve(obj,source));
            bindings.push_back({obj.id(),source,slot});
            return slot;
        };

        // 每个可见实例独立变换，add_mesh 负责把局部索引偏移到全局顶点表。
        // 只复制工作网格，不修改共享资源。原始材质和纹理由所有实例复用。
        for(const auto& object : world_.objects()){
            if(!object.is_mesh() || !object.is_renderable()) continue;
            const auto* resource = resources_.find(object.mesh_resource());
            if(!resource){
                error_message = "Unknown mesh resource: " + object.name;
                return false;
            }
            mesh instance = resource->geometry;
            transform_mesh(instance,object.world_matrix(),*object.normal_matrix());
            auto ids = resource->triangle_material_ids;
            // 同一实例中使用相同源材质的面共用一个槽。
            std::unordered_map<int,int> slots;
            for(int& id : ids){
                auto entry = slots.try_emplace(id, -1);
                if(entry.second) entry.first->second = register_slot(object,id);
                id = entry.first->second;
            }
            if(!scene.add_mesh(instance,ids)){
                error_message = "Failed to add mesh instance: " + object.name;
                return false;
            }
        }

        // 地面单独收集，不依赖任何 OBJ 实例是否可见。
        mesh world_mesh;
        std::vector<int> material_ids;
        for(const scene_object& object : world_.objects()){
            if(!object.is_solid() || !object.is_renderable()){
                continue;
            }

            const solid_properties& solid = object.solid;
            const auto& world = object.world_matrix();
            const int slot = register_slot(object,-1);

            // ================= 球体 =================
            if(solid.type == solid_type::sphere){
                const auto center = object.world_position();
                float radius = 0.0f;
                if(!extract_sphere_radius(world,radius)){
                    error_message = "CUDA sphere requires uniform scaling: " + object.name;
                    return false;
                }

                if(scene.add_sphere(
                        point3(center.x,center.y,center.z),
                        radius,
                        slot
                    ) < 0){
                    error_message = "Invalid scene sphere.";
                    return false;
                }
            }
            // ================= 平面 =================
            else if(solid.type == solid_type::plane){
                const auto& normal_mat = *object.normal_matrix();
                const auto normal = math3d::normalize(
                    normal_mat * math3d::vec3(0,1,0)
                );
                auto make_corner = [&](float x,float z){
                    const math3d::vec4 p =
                        world * math3d::vec4(
                            x,
                            0.0f,
                            z,
                            1.0f
                        );

                    vertex v(point3(p.x,p.y,p.z));

                    v.normal = vec3(
                        normal.x,
                        normal.y,
                        normal.z
                    );

                    return v;
                };

                world_mesh.append_quad(
                    make_corner(-1.0f,-1.0f),
                    make_corner(-1.0f, 1.0f),
                    make_corner( 1.0f, 1.0f),
                    make_corner( 1.0f,-1.0f)
                );

                material_ids.insert(material_ids.end(),2,slot);
            }
        }

        // ================= 添加球形面光源 =================

        // 发光图元和 NEE 采样器必须使用同一组参数，关灯时同时移除二者。
        const sphere_light next_light(
            point3(source.center.x, source.center.y, source.center.z), source.radius,
            color(source.emission.x, source.emission.y, source.emission.z));
        if(source.enabled() && scene.add_sphere(
            next_light.center, next_light.radius,
            make_emissive_lambertian(color(0,0,0), next_light.emission)) < 0){
            error_message = "Invalid sphere light.";
            return false;
        }

        // ================= 添加三角形 Mesh =================

        if(!world_mesh.indices.empty() && !scene.add_mesh(world_mesh,material_ids)){
            error_message = "Failed to add CUDA mesh.";
            return false;
        }

        // ================= 构建 BVH =================

        // 全部隐藏时保留天空，空视图的求交循环会直接返回未命中。
        if(scene.shapes().empty()){
            gpu_.release();
            bindings_.clear();
            table_.clear();
            light_ = {};
            return true;
        }
        if(!scene.build_acceleration()){
            error_message = "Failed to build CUDA BVH.";
            return false;
        }

        // ================= 上传 GPU =================

        if(!gpu_.upload(scene,error_message)){
            return false;
        }

        bindings_ = std::move(bindings);
        table_ = scene.materials();
        light_ = next_light;
        std::printf(
            "CUDA scene rebuilt: %zu shapes,%zu BVH nodes\n",
            scene.shapes().size(),
            scene.bvh_nodes().size()
        );

        return true;
    }
};
