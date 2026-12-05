#ifndef DEVICE_SCENE_CUH
#define DEVICE_SCENE_CUH

#include "../../geometry/hittable_list.cuh"
#include "../../scene/scene_builder.cuh"
#include "../../geometry/mesh.cuh"
#include <string>
#include <cstddef>

class device_scene{
public:
    shape* device_shapes = nullptr;
    vertex* device_vertices = nullptr;
    bvh_node* device_bvh_nodes = nullptr;
    material* device_materials = nullptr;

    hittable_list view;

    device_scene() = default;
    
    ~device_scene(){
        release();
    }

    // 禁止复制，防止重复释放同一块显存
    device_scene(const device_scene&) = delete;
    device_scene& operator = (const device_scene&) = delete;

    void release(){
        if(device_shapes != nullptr){
            cudaFree(device_shapes);
            device_shapes = nullptr;
        }

        if(device_vertices != nullptr){
            cudaFree(device_vertices);
            device_vertices = nullptr;
        }

        if(device_bvh_nodes != nullptr){
            cudaFree(device_bvh_nodes);
            device_bvh_nodes = nullptr;
        }

        if(device_materials != nullptr){
            cudaFree(device_materials);
            device_materials = nullptr;
        }

        view = hittable_list();
    }

    // 把 CPU 场景数据上传到 GPU
    bool upload(
        const scene_builder& host_scene,
        const mesh& host_mesh,
        std::string& error_message
    ){
        release();

        if(host_scene.shapes.empty() ||
           host_mesh.vertices.empty() ||
           host_scene.bvh_nodes.empty() ||
           host_scene.materials.empty()
        ){
            error_message = "无法上传不完整的场景.";
            return false;
        }

        if(!copy_array(
            device_shapes,
            host_scene.shapes.data(),
            host_scene.shapes.size(),
            "shapes",
            error_message
        ) ||
        !copy_array(
            device_vertices,
            host_mesh.vertices.data(),
            host_mesh.vertices.size(),
            "vertices",
            error_message
        ) ||
        !copy_array(
            device_bvh_nodes,
            host_scene.bvh_nodes.data(),
            host_scene.bvh_nodes.size(),
            "bvh_nodes",
            error_message
        ) ||
        !copy_array(
            device_materials,
            host_scene.materials.data(),
            host_scene.materials.size(),
            "materials",
            error_message
        )){
            release();
            return false;
        }

        view.objects = device_shapes;
        view.vertices = device_vertices;
        view.bvh_nodes = device_bvh_nodes;
        view.materials = device_materials;
        view.count = static_cast<int>(host_scene.shapes.size());
        view.bvh_count = static_cast<int>(host_scene.bvh_nodes.size());
        view.material_count = static_cast<int>(host_scene.materials.size());

        error_message.clear();
        return true;
    }
private:
    template<typename T>
    bool copy_array(
        T*& device_data,
        const T* host_data,
        size_t count,
        const char* label,
        std::string& error_message
    ){
        const size_t bytes = count * sizeof(T);
        cudaError_t result = cudaMalloc(reinterpret_cast<void**>(&device_data),bytes);

        if(result != cudaSuccess){
            error_message = std::string("cudaMalloc failed for ") + label + ":" + cudaGetErrorString(result);
            return false;
        }

        result = cudaMemcpy(
            device_data,
            host_data,
            bytes,
            cudaMemcpyHostToDevice
        );

        if(result != cudaSuccess){
            error_message = std::string("cudaMemcpy failed for ") + label + ": " + cudaGetErrorString(result);
            return false;
        }

        return true;
    }
};
#endif