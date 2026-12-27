#pragma once

#include "scene_transform.cuh"
#include "scene_builder.cuh"
#include "scene_object.hpp"
#include "mesh_library.cuh"
#include "../loading/material_converter.cuh"
#include "../gpu/cuda/device_scene.cuh"
#include "../rendering/path_tracer/light.cuh"
#include <cstdio>

// 借用固定的 CPU 网格、材质表和物体列表。首次进入 CUDA 时才上传纹理。
// gpu_ 最后声明，确保材质借用的显存比场景活得更久。
class trace_scene {
    const mesh_library& resources_;
    const std::vector<scene_object>& objects_;
    sphere_light light_;
    obj_material_texture_set textures_{0};
    std::vector<material> materials_;
    bool materials_ready_ = false;
    device_scene gpu_;

    // 从世界变换矩阵提取单位球体的世界半径
    static bool extract_sphere_radius(
        const math3d::mat4& world,
        float& radius
    ){
        const math3d::mat3 linear = math3d::linear_part(world);

        const auto x = linear.column(0);
        const auto y = linear.column(1);
        const auto z = linear.column(2);
       
        const float sx = math3d::length(x);
        const float sy = math3d::length(y);
        const float sz = math3d::length(z);

        if(!std::isfinite(sx) ||
            !std::isfinite(sy) ||
            !std::isfinite(sz) ||
            sx <= 0.0f ||
            sy <= 0.0f ||
            sz <= 0.0f){
            return false;
        }

        constexpr float epsilon = 1e-4f;

        const float max_scale = std::max({sx,sy,sz});

        if(std::fabs(sx - sy) > epsilon * max_scale ||
            std::fabs(sx - sz) > epsilon * max_scale ||
            std::fabs(sy - sz) > epsilon * max_scale){
            return false;
        }

        const auto nx = x / sx;
        const auto ny = y / sy;
        const auto nz = z / sz;

        if(std::fabs(math3d::dot(nx,ny)) > epsilon ||
            std::fabs(math3d::dot(nx,nz)) > epsilon ||
            std::fabs(math3d::dot(ny,nz)) > epsilon){
            return false;
        }
        radius = sx;

        return true;
    }

public:
    trace_scene(const mesh_library& resources,
                const std::vector<scene_object>& objects,const sphere_light& light)
        : resources_(resources),objects_(objects),light_(light){}

    hittable_list view() const { return gpu_.view(); }
    const sphere_light& light() const { return light_; }

    // 模型移动时只重建世界空间几何和 BVH。纹理和材质在各次重建间复用。
    bool rebuild(std::string& error_message){
        if(!materials_ready_){
            if(!upload_obj_material_textures(resources_.materials(),textures_,error_message) ||
                !convert_obj_materials(resources_.materials(),textures_,materials_,error_message)){
                textures_.release();
                materials_.clear();
                return false;
            }
            materials_ready_ = true;
        }

        // ================= 创建 CPU 场景 =================

        scene_builder scene;

        // 按照 OBJ 材质顺序注册
        for(const material& mat : materials_){
            scene.add_material(mat);
        }

        // 没有指定材质的三角形使用默认材质
        const int default_material = scene.add_material(
            make_lambertian(color(0.8f,0.8f,0.8f))
        );

        // 每个可见实例独立变换，add_mesh 负责把局部索引偏移到全局顶点表。
        // 只复制工作网格，不修改共享资源。材质和纹理由所有实例复用。
        for(const auto& object : objects_){
            if(!object.is_mesh() || !object.is_renderable()) continue;
            const auto* resource = resources_.find(object.mesh_resource());
            if(!resource){
                error_message = "Unknown mesh resource: " + object.name;
                return false;
            }
            mesh instance = resource->geometry;
            transform_mesh(instance,object.world_matrix(),*object.normal_matrix());
            auto ids = resource->triangle_material_ids;
            for(int& id : ids){
                if(id < 0) id = default_material;
            }
            if(!scene.add_mesh(instance,ids)){
                error_message = "Failed to add mesh instance: " + object.name;
                return false;
            }
        }

        // 地面单独收集，不依赖任何 OBJ 实例是否可见。
        mesh world_mesh;
        std::vector<int> material_ids;
        for(const scene_object& object : objects_){
            if(!object.is_solid() || !object.is_renderable()){
                continue;
            }

            const solid_properties& solid = object.solid;
            const auto& rgb = solid.base_color;
            const auto& world = object.world_matrix();

            material mat = make_pbr_material(
                color(rgb.x,rgb.y,rgb.z)
            );

            mat.roughness = solid.roughness;
            mat.metallic = solid.metallic;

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
                        mat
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

                const int floor_material = scene.add_material(mat);

                material_ids.push_back(floor_material);
                material_ids.push_back(floor_material);
            }
        }

        // ================= 添加球形面光源 =================

        if(scene.add_sphere(
            light_.center,
            light_.radius,
            make_emissive_lambertian(
                color(0.0f,0.0f,0.0f),
                light_.emission
            )
        ) < 0){
            error_message = "Invalid sphere light.";
            return false;
        }

        // ================= 添加三角形 Mesh =================

        if(!world_mesh.indices.empty() && !scene.add_mesh(world_mesh,material_ids)){
            error_message = "Failed to add CUDA mesh.";
            return false;
        }

        // ================= 构建 BVH =================

        if(!scene.build_acceleration()){
            error_message = "Failed to build CUDA BVH.";
            return false;
        }

        // ================= 上传 GPU =================

        if(!gpu_.upload(scene,error_message)){
            return false;
        }

        std::printf(
            "CUDA scene rebuilt: %zu shapes,%zu BVH nodes\n",
            scene.shapes().size(),
            scene.bvh_nodes().size()
        );

        return true;
    }
};
