#version 330 core

// 顶点属性
layout (location = 0) in vec3 in_position;
layout (location = 1) in vec2 in_uv;
layout (location = 2) in vec3 in_normal;

// MVP 矩阵
uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_projection;

// 输出给片段着色器
out vec2 v_uv;
out vec3 v_world_normal;
out vec3 v_world_position;

void main() {
    // 局部坐标 -> 世界坐标
    vec4 world_position = u_model * vec4(in_position, 1.0);

    v_world_position = world_position.xyz;

    // 世界坐标 -> 裁剪坐标
    gl_Position =
        u_projection * u_view * world_position;

    // 计算法线矩阵，正确处理非均匀缩放
    mat3 normal_matrix =
        transpose(inverse(mat3(u_model)));

    // 将法线变换到世界空间
    v_world_normal =
        normalize(normal_matrix * in_normal);

    // 传递纹理坐标
    v_uv = in_uv;
}
