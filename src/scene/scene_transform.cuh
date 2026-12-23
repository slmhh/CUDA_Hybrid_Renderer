#pragma once

#include "../core/math3d.hpp"
#include "../geometry/mesh.cuh"

// 只修改本次构建的网格副本，避免多次变换累计误差。
inline void transform_mesh(mesh& geometry, const math3d::mat4& model) {
    for (vertex& v : geometry.vertices) {

        // 顶点位置转换到世界空间
        const math3d::vec4 p =
            model * math3d::vec4(
                v.position.x,
                v.position.y,
                v.position.z,
                1.0f
            );

        v.position = point3(p.x, p.y, p.z);

        // 当前只允许旋转和等比例缩放。方向使用 w=0 排除平移。
        const math3d::vec4 n =
            model * math3d::vec4(
                v.normal.x,
                v.normal.y,
                v.normal.z,
                0.0f
            );

        const vec3 transformed_normal(n.x, n.y, n.z);

        if (!transformed_normal.near_zero()) {
            v.normal = unit_vector(transformed_normal);
        }
    }
}
