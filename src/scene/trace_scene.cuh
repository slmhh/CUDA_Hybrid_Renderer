#pragma once

#include "scene_transform.cuh"
#include "scene_builder.cuh"
#include "solid_object.hpp"
#include "../loading/mesh_converter.cuh"
#include "../loading/material_converter.cuh"
#include "../gpu/cuda/device_scene.cuh"
#include "../rendering/path_tracer/light.cuh"
#include <cstdio>

// 借用固定的 CPU 网格、材质表和物体列表。首次进入 CUDA 时才上传纹理。
// gpu_ 最后声明，确保材质借用的显存比场景活得更久。
class trace_scene {
    const obj_mesh_data& mesh_;
    const std::vector<obj_material>& sources_;
    const std::vector<solid_object>& objects_;
    sphere_light light_;
    obj_material_texture_set textures_{0};
    std::vector<material> materials_;
    bool materials_ready_ = false;
    device_scene gpu_;

public:
    trace_scene(const obj_mesh_data& geometry, const std::vector<obj_material>& sources,
                const std::vector<solid_object>& objects, const sphere_light& light)
        : mesh_(geometry), sources_(sources), objects_(objects), light_(light) {}

    hittable_list view() const { return gpu_.view(); }
    const sphere_light& light() const { return light_; }

    // 模型移动时只重建世界空间几何和 BVH。纹理和材质在各次重建间复用。
    bool rebuild(const math3d::mat4& model, std::string& error_message) {
        if (!materials_ready_) {
            if (!upload_obj_material_textures(sources_, textures_, error_message) ||
                !convert_obj_materials(sources_, textures_, materials_, error_message)) {
                textures_.release();
                materials_.clear();
                return false;
            }
            materials_ready_ = true;
        }

        // ================= 创建 CPU 场景 =================

        scene_builder scene;

        // 复制原始 Mesh，避免反复修改原始顶点
        mesh world_mesh = mesh_.geometry;

        // 保留每个三角形关联的材质编号
        std::vector<int> material_ids =
            mesh_.triangle_material_ids;

        // 按照 OBJ 材质顺序注册
        for (const material& mat : materials_) {
            scene.add_material(mat);
        }

        // 没有指定材质的三角形使用默认材质
        const int default_material = scene.add_material(
            make_lambertian(color(0.8f, 0.8f, 0.8f))
        );

        for (int& id : material_ids) {
            if (id < 0 ||
                id >= static_cast<int>(materials_.size())) {
                id = default_material;
            }
        }

        // ================= 模型变换 =================

        if(!transform_mesh(world_mesh,model)){
            error_message = "Model transform is singular or ill-conditioned.";
            return false;
        }

        // ================= 添加地面和球体 =================
        for (const solid_object& object : objects_) {

            const auto& pos = object.position;
            const auto& scale = object.scale;
            const auto& rgb = object.base_color;

            // 创建与 OpenGL 对应的 PBR 材质
            material mat = make_pbr_material(
                color(rgb.x, rgb.y, rgb.z)
            );

            mat.roughness = object.roughness;
            mat.metallic = object.metallic;

            if (object.type == solid_type::sphere) {

                // 当前球体使用等比例缩放
                if (scene.add_sphere(point3(pos.x, pos.y, pos.z), scale.x, mat) < 0) {
                    error_message = "Invalid scene sphere.";
                    return false;
                }
            }
            else {

                // 创建地面的一个顶点
                auto make_corner = [&](float x, float z) {

                    vertex v(point3(
                        pos.x + x * scale.x,
                        pos.y,
                        pos.z + z * scale.z
                    ));

                    // 地面法线朝上
                    v.normal = vec3(0.0f, 1.0f, 0.0f);

                    return v;
                };

                // 一个四边形由两个三角形组成
                world_mesh.append_quad(
                    make_corner(-1.0f, -1.0f),
                    make_corner(-1.0f,  1.0f),
                    make_corner( 1.0f,  1.0f),
                    make_corner( 1.0f, -1.0f)
                );

                const int floor_material =
                    scene.add_material(mat);

                // 地面的两个三角形使用同一个材质
                material_ids.push_back(floor_material);
                material_ids.push_back(floor_material);
            }
        }

        // ================= 添加球形面光源 =================

        if (scene.add_sphere(
            light_.center,
            light_.radius,
            make_emissive_lambertian(
                color(0.0f, 0.0f, 0.0f),
                light_.emission
            )
        ) < 0) {
            error_message = "Invalid sphere light.";
            return false;
        }

        // ================= 添加三角形 Mesh =================

        if (!scene.add_mesh(world_mesh, material_ids)) {
            error_message = "Failed to add CUDA mesh.";
            return false;
        }

        // ================= 构建 BVH =================

        if (!scene.build_acceleration()) {
            error_message = "Failed to build CUDA BVH.";
            return false;
        }

        // ================= 上传 GPU =================

        if (!gpu_.upload(scene, error_message)) {
            return false;
        }

        std::printf(
            "CUDA scene rebuilt: %zu shapes, %zu BVH nodes\n",
            scene.shapes().size(),
            scene.bvh_nodes().size()
        );

        return true;
    }
};
