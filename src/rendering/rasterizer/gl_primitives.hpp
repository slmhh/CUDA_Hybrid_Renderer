#ifndef GL_PRIMITIVES_HPP
#define GL_PRIMITIVES_HPP

#include "gl_mesh.hpp"

#include <cmath>
#include <vector>

inline gl_mesh make_gl_plane(){
    const gl_vertex vertices[] = {
        {-1.0f, 0.0f, -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f},
        {-1.0f, 0.0f,  1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f},
        { 1.0f, 0.0f,  1.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f},
        { 1.0f, 0.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f}
    };

    const unsigned int indices[] = {
        0,1,2,
        0,2,3
    };

    return gl_mesh(
        vertices,
        4,
        indices,
        6
    );
}

inline gl_mesh make_gl_uv_sphere(){
    constexpr int sectors = 64; // 经线方向
    constexpr int stacks  = 32; // 纬线方向

    constexpr float pi = 3.14159265358979323846f;

    std::vector<gl_vertex> vertices;
    std::vector<unsigned int> indices;
    
    vertices.reserve((stacks + 1) * (sectors + 1));
    indices.reserve((6 * sectors * (stacks + 1)));  // 跳过两极

    // ================= 生成球面顶点 =================
    for(int i = 0;i <= stacks;i++){
        const float t = static_cast<float>(i) / stacks;
        const float theta = pi * t;

        const float ring_radius = (i == 0 || i == stacks) ? 0.0f : std::sin(theta);
        const float y = std::cos(theta);
        for(int j = 0;j <= sectors;j++){
            const float u = static_cast<float>(j) / sectors;
            const float phi = (j == sectors) ? 0.0f : 2.0f * pi * u;

            const float x = ring_radius * std::cos(phi);
            const float z = ring_radius * std::sin(phi);

            const float v = 1.0f - t;

            vertices.push_back({
                x,y,z,      // 顶点坐标
                u,v,        // UV坐标
                x,y,z       // 单位求的顶点法线
            });
        }
    }
    
    // ================= 生成三角形索引 =================
    constexpr unsigned int row_size = sectors + 1;
    for(int i = 0;i < stacks;i++){
        for(int j = 0;j < sectors;j++){
            const unsigned int a = i * row_size + j;
            const unsigned int b = a + 1;
            const unsigned int c = a + row_size;
            const unsigned int d = c + 1;

            // 第一个三角形
            if(i != 0){
                indices.push_back(a);
                indices.push_back(b);
                indices.push_back(c);
            }

            // 第二个三角形
            if(i != stacks - 1){
                indices.push_back(b);
                indices.push_back(d);
                indices.push_back(c);
            }
        }
    }

    return gl_mesh(
        vertices.data(),
        vertices.size(),
        indices.data(),
        indices.size()
    );
}
#endif