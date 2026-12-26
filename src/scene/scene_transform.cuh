#pragma once

#include "../core/math3d.hpp"
#include "../geometry/mesh.cuh"

// 只修改本次构建的网格副本，避免多次变换累计误差。
inline void transform_mesh(
    mesh& geometry,
    const math3d::mat4& model,
    const math3d::mat3& normal_mat
){
    for(vertex& v : geometry.vertices){
        // ================= 顶点位置 =================

        // 使用齐次坐标 w=1，使平移变换生效
        const math3d::vec4 p =
            model * math3d::vec4(
                v.position.x,
                v.position.y,
                v.position.z,
                1.0f
            );
        v.position = point3(p.x,p.y,p.z);

        // ================= 顶点法线 =================
        // 将渲染器中的 vec3 转换为数学库中的 vec3
        const math3d::vec3 local_normal(
            v.normal.x,
            v.normal.y,
            v.normal.z
        );

        // 逆转置矩阵变换法线
        const math3d::vec3 transformed_normal = normal_mat * local_normal;

        // 重新归一化，恢复单位法线
        const math3d::vec3 world_normal = math3d::normalize(transformed_normal);

        // 转回路径追踪器使用的 vec3
        v.normal = vec3(
            world_normal.x,
            world_normal.y,
            world_normal.z
        );
    }
}

// 兼容尚未接入 Scene 缓存的调用方
[[nodiscard]] inline bool transform_mesh(
    mesh& geometry,
    const math3d::mat4& model
){
    math3d::mat3 normal_mat;
    if(!math3d::normal_matrix(model,normal_mat)){
        return false;
    }
    transform_mesh(geometry,model,normal_mat);
    return true;
}