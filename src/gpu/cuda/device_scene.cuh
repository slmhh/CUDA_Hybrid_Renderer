#ifndef DEVICE_SCENE_CUH
#define DEVICE_SCENE_CUH

#include "../../geometry/hittable_list.cuh"
#include "../../scene/scene_builder.cuh"
#include <utility>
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

    // 只接受同一个已构建场景。先完整上传到临时对象，成功后再替换旧资源。
    bool upload(const scene_builder& host_scene, std::string& error_message) {
        if (!host_scene.ready()) {
            error_message = "Scene is empty or BVH needs rebuilding.";
            return false;
        }
        device_scene next;
        if (!next.upload_arrays(host_scene, error_message)) return false;
        std::swap(device_shapes, next.device_shapes);
        std::swap(device_vertices, next.device_vertices);
        std::swap(device_bvh_nodes, next.device_bvh_nodes);
        std::swap(device_materials, next.device_materials);
        std::swap(view, next.view);
        return true;
    }

private:
    // 纯球体场景没有顶点
    bool upload_arrays(const scene_builder& host_scene, std::string& error_message) {
        if(!copy_array(
            device_shapes,
            host_scene.shapes().data(),
            host_scene.shapes().size(),
            "shapes",
            error_message
        ) ||
        !copy_array(
            device_vertices,
            host_scene.vertices().data(),
            host_scene.vertices().size(),
            "vertices",
            error_message
        ) ||
        !copy_array(
            device_bvh_nodes,
            host_scene.bvh_nodes().data(),
            host_scene.bvh_nodes().size(),
            "bvh_nodes",
            error_message
        ) ||
        !copy_array(
            device_materials,
            host_scene.materials().data(),
            host_scene.materials().size(),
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
        view.count = static_cast<int>(host_scene.shapes().size());
        view.bvh_count = static_cast<int>(host_scene.bvh_nodes().size());
        view.material_count = static_cast<int>(host_scene.materials().size());

        error_message.clear();
        return true;
    }
    template<typename T>
    bool copy_array(
        T*& device_data,
        const T* host_data,
        size_t count,
        const char* label,
        std::string& error_message
    ){
        if (count == 0) return true;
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