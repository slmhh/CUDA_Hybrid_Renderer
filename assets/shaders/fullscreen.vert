#version 330 core

out vec2 v_uv;

// 是否需要垂直翻转纹理坐标
uniform bool u_flip_y;

void main() {

    // 使用三个顶点覆盖整个屏幕
    vec2 positions[3] = vec2[3](
        vec2(-1.0, -1.0),
        vec2( 3.0, -1.0),
        vec2(-1.0,  3.0)
    );

    vec2 position = positions[gl_VertexID];

    // NDC 坐标转换为 UV 坐标
    v_uv = position * 0.5 + 0.5;

    // CUDA 图像的第一行位于图像顶部
    if (u_flip_y) {
        v_uv.y = 1.0 - v_uv.y;
    }

    gl_Position = vec4(position, 0.0, 1.0);
}
