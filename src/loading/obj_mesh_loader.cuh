#ifndef OBJ_MESH_LOADER_CUH
#define OBJ_MESH_LOADER_CUH

#define TINYOBJLOADER_IMPLEMENTATION
#include "../../third_party/tiny_obj_loader.h"

#include "../geometry/mesh.cuh"
#include "../gpu/cuda/useful.cuh"

#include <string>
#include <vector>

// 一次 OBJ 加载的结果：网格、每个三角形的材质编号、OBJ/MTL 材质表
struct obj_mesh_source{
    tinyobj::attrib_t attrib;
    std::vector<tinyobj::shape_t> shapes;
    std::vector<tinyobj::material_t> materials;
};

// 保存模型朝向变换中预先计算好的 sin/cos，避免每处理一个顶点都重复计算
struct obj_orientation{
    float up_cos;
    float up_sin;
    float yaw_cos;
    float yaw_sin;

    // explicit 防止隐式构造
    explicit obj_orientation(float yaw_degrees){
        const float up_angle = degrees_to_radians(-90.00f);
        const float yaw_angle = degrees_to_radians(yaw_degrees);

        up_cos = cosf(up_angle);
        up_sin = sinf(up_angle);
        yaw_cos = cosf(yaw_angle);
        yaw_sin = sinf(yaw_angle);
    }

    // 先绕 X 轴旋转 -90°，把 Z-up 模型转成 Y-up；
    // 再绕 Y 轴旋转，让模型面向目标方向。
    point3 position(const point3& p) const {
        const float x_after_x = p.x;
        const float y_after_x = up_cos * p.y - up_sin * p.z;
        const float z_after_x = up_sin * p.y + up_cos * p.z;

        return point3(
            yaw_cos * x_after_x + yaw_sin * z_after_x,
            y_after_x,
            -yaw_sin * x_after_x + yaw_cos * z_after_x
        );
    }

    // 法线和位置使用相同的旋转，但法线不需要平移。
    vec3 direction(const vec3& v) const {
        const float x_after_x = v.x;
        const float y_after_x = up_cos * v.y - up_sin * v.z;
        const float z_after_x = up_sin * v.y + up_cos * v.z;

        return vec3(
            yaw_cos * x_after_x + yaw_sin * z_after_x,
            y_after_x,
            -yaw_sin * x_after_x + yaw_cos * z_after_x
        );
    }
};

// 保存把模型摆到场景中的参数
struct obj_model_placement{
    obj_orientation orientation;
    point3 center;                  // 旋转后模型包围盒在 XZ 平面上的中心
    float min_y;                    // 旋转后的最低点
    float scale;                    // 把模型高度缩放到目标值
    float floor_height;             // 模型摆放到的地面高度

    obj_model_placement(float yaw_degrees,float ground_y):
        orientation(yaw_degrees),
        center(0.0f,0.0f,0.0f),
        min_y(0.0f),
        scale(1.0f),
        floor_height(ground_y){}
};

// 根据模型的顶点和旋转角度，计算出之后摆放模型所需的参数
inline bool compute_obj_placement(
    const obj_mesh_source& source,
    float target_height,
    obj_model_placement& placement,
    std::string& error_message
){
    const auto& positions = source.attrib.vertices;

    if(positions.size() < 3){
        error_message = "OBJ没有包含顶点坐标";
        return false;
    }

    if(target_height <= 0.0f){
        error_message = "目标模型高度必须为正值";
        return false;
    }

    // 用第一个顶点初始化包围盒的最小值和最大值
    const point3 first_position = placement.orientation.position(
        point3(positions[0],positions[1],positions[2])
    );
    point3 oriented_min = first_position;
    point3 oriented_max = first_position;

    // 对所有位置应用朝向旋转，再逐轴更新包围盒边界。
    for(size_t i = 0;i + 2 < positions.size();i += 3){
        const point3 p = placement.orientation.position(
            point3(positions[i],positions[i + 1],positions[i + 2])
        );

        oriented_min.x = fminf(oriented_min.x, p.x);
        oriented_min.y = fminf(oriented_min.y, p.y);
        oriented_min.z = fminf(oriented_min.z, p.z);

        oriented_max.x = fmaxf(oriented_max.x, p.x);
        oriented_max.y = fmaxf(oriented_max.y, p.y);
        oriented_max.z = fmaxf(oriented_max.z, p.z);
    }

    const float original_height = oriented_max.y - oriented_min.y;
    if(original_height <= 1e-8f){
        error_message = "OBJ旋转后没有可用的垂直范围";
        return false;
    }

    placement.center = point3(
        0.5f * (oriented_min.x + oriented_max.x),
        0.0f,
        0.5f * (oriented_min.z + oriented_max.z)
    );
    placement.min_y = oriented_min.y;
    placement.scale = target_height / original_height;

    error_message.clear();
    return true;
}

// 把 OBJ 的一个角点转换为渲染器使用的 vertex
inline bool convert_obj_corner(
    const obj_mesh_source& source,
    const tinyobj::index_t& obj_index,
    const obj_model_placement& placement,
    vertex& output,
    std::string& error_message
) {
    const tinyobj::attrib_t& attrib = source.attrib;

    // 读取位置索引，并验证它在 OBJ 位置数组的范围内。
    if (obj_index.vertex_index < 0) {
        error_message = "OBJ没有一个合法的位置下标";
        return false;
    }

    const std::size_t p =
        static_cast<std::size_t>(obj_index.vertex_index) * 3;

    if (p + 2 >= attrib.vertices.size()) {
        error_message = "OBJ的位置下标超出范围";
        return false;
    }

    // 旋转、居中、缩放，并将模型底部放到指定地面高度
    const point3 source_position(
        attrib.vertices[p],
        attrib.vertices[p + 1],
        attrib.vertices[p + 2]
    );
    const point3 oriented_position =
        placement.orientation.position(source_position);

    output.position = point3(
        (oriented_position.x - placement.center.x) * placement.scale,
        placement.floor_height +
            (oriented_position.y - placement.min_y) * placement.scale,
        (oriented_position.z - placement.center.z) * placement.scale
    );

    // UV 使用独立索引；OBJ 缺少 UV 时，vertex 默认值保持为 (0, 0)
    if (obj_index.texcoord_index >= 0) {
        const std::size_t t =
            static_cast<std::size_t>(obj_index.texcoord_index) * 2;

        if (t + 1 >= attrib.texcoords.size()) {
            error_message = "OBJ UV index is out of range.";
            return false;
        }

        output.uv = make_float2(
            attrib.texcoords[t],
            attrib.texcoords[t + 1]
        );
    }

    // 法线同样使用独立索引，只旋转方向，不做位置的平移和缩放
    if (obj_index.normal_index >= 0) {
        const std::size_t n =
            static_cast<std::size_t>(obj_index.normal_index) * 3;

        if (n + 2 >= attrib.normals.size()) {
            error_message = "OBJ normal index is out of range.";
            return false;
        }

        const vec3 source_normal(
            attrib.normals[n],
            attrib.normals[n + 1],
            attrib.normals[n + 2]
        );

        if (!source_normal.near_zero()) {
            output.normal = unit_vector(
                placement.orientation.direction(source_normal)
            );
        }
    }

    error_message.clear();
    return true;
}

struct obj_mesh_data{
    mesh geometry;
    std::vector<int> triangle_material_ids;
};

// 把 tinyobjloader 的原始数据转换为 mesh
inline bool convert_obj_mesh(
    const obj_mesh_source& source,  // 上一步读取的 OBJ 原始数据
    float target_height,
    float floor_height,
    float model_yaw_degrees,        // 控制模型大小、落地位置和朝向
    obj_mesh_data& output,          // 接收转换后的 mesh 和每个三角形的材质编号
    std::string& error_message      // 转换失败时告诉调用方原因
){
    output.geometry.vertices.clear();
    output.geometry.indices.clear();
    output.triangle_material_ids.clear();
    error_message.clear();

    // 算出旋转、缩放、居中和落地所需的参数
    obj_model_placement placement(model_yaw_degrees,floor_height);
      if (!compute_obj_placement(
            source,
            target_height,
            placement,
            error_message
        )) {
        return false;
    }

    for (const tinyobj::shape_t& obj_shape : source.shapes) {
        const auto& obj_indices = obj_shape.mesh.indices;

        if (obj_indices.size() % 3 != 0) {
            error_message = "OBJ indices are not triangulated.";
            return false;
        }

        // tinyobjloader 已把多边形三角化；每 3 个索引就是一个三角形。
        for (std::size_t i = 0; i < obj_indices.size(); i += 3) {
            const std::size_t face_index = i / 3;

            // 记录这个三角形在 OBJ/MTL 中使用的材质编号。
            const int material_id =
                face_index < obj_shape.mesh.material_ids.size()
                    ? obj_shape.mesh.material_ids[face_index]
                    : -1;
            output.triangle_material_ids.push_back(material_id);

            vertex triangle_vertices[3];

            // OBJ 的位置、UV、法线各自使用独立索引，逐个角点读取。
            for (int corner = 0; corner < 3; ++corner) {
                const tinyobj::index_t& obj_index = obj_indices[i + corner];

                if (!convert_obj_corner(
                        source,
                        obj_index,
                        placement,
                        triangle_vertices[corner],
                        error_message
                    )) {
                    return false;
                }
            }

            // 用三角形边的叉积计算面法线，供缺少 OBJ 法线的角点使用。
            const vec3 face_cross = cross(
                triangle_vertices[1].position - triangle_vertices[0].position,
                triangle_vertices[2].position - triangle_vertices[0].position
            );
            const vec3 face_normal = face_cross.near_zero()
                ? vec3(0.0f, 0.0f, 0.0f)
                : unit_vector(face_cross);

            for (int corner = 0; corner < 3; ++corner) {
                if (triangle_vertices[corner].normal.near_zero()) {
                    triangle_vertices[corner].normal = face_normal;
                }

                // 每个三角形角点单独存储，保留 OBJ 中不同的 UV 和法线。
                const int new_index =
                    static_cast<int>(output.geometry.vertices.size());

                output.geometry.vertices.push_back(triangle_vertices[corner]);
                output.geometry.indices.push_back(new_index);
            }
        }
    }

    if (output.geometry.triangle_count() == 0 || !output.geometry.valid()) {
        error_message = "Converted OBJ mesh is empty or invalid.";
        return false;
    }

    return true;
}

// 读取 OBJ  和它引用的 MTL
inline bool load_obj_source(
    const std::string& obj_path,
    obj_mesh_source& output,
    std::string& warning,
    std::string& error
){
    // 获取父目录路径
    const size_t separator = obj_path.find_last_of("/\\");
    const std::string base_dir = 
        (separator == std::string::npos) ? "./" : obj_path.substr(0,separator + 1);

        warning.clear(),error.clear();

        return tinyobj::LoadObj(
            &output.attrib,
            &output.shapes,
            &output.materials,
            &warning,
            &error,
            obj_path.c_str(),
            base_dir.c_str(),
            true // 将OBJ面三角化
        );
}
#endif