#ifndef MESH_CUH
#define MESH_CUH

#include<vector>
#include"vertex.cuh"
#include"triangle.cuh"

struct mesh{
    std::vector<vertex> vertices;   // 顶点数据
    std::vector<int> indices;       // 顶点数组的下标，每三个索引为一个三角形

    bool valid() const{
        if(indices.size() % 3 != 0){
            return false;
        }

        for(int index : indices){
            if(index < 0 || static_cast<size_t>(index) >= vertices.size()){
                return false;
            }
        }
        return true;
    }

    size_t triangle_count() const {
        return indices.size() / 3;
    }

    void append_quad(
        const vertex& v0,
        const vertex& v1,
        const vertex& v2,
        const vertex& v3
    ) {
        const int first_vertex = static_cast<int>(vertices.size());

        vertices.push_back(v0);
        vertices.push_back(v1);
        vertices.push_back(v2);
        vertices.push_back(v3);

        indices.push_back(first_vertex);
        indices.push_back(first_vertex + 1);
        indices.push_back(first_vertex + 2);

        indices.push_back(first_vertex);
        indices.push_back(first_vertex + 2);
        indices.push_back(first_vertex + 3);
    }

    // 根据网格三角形计算面积加权的顶点法线,调用前必须保证 valid() 为 true。
    void compute_vertex_normals(){
        for(vertex& v : vertices){
            v.normal = vec3(0.0f,0.0f,0.0f);
        }

        for(size_t i = 0;i < indices.size();i += 3){
            const int i0 = indices[i];
            const int i1 = indices[i + 1];
            const int i2 = indices[i + 2];

            const point3& p0 = vertices[i0].position;
            const point3& p1 = vertices[i1].position;
            const point3& p2 = vertices[i2].position;

            const vec3 face_normal = cross(p1 - p0,p2 - p0);

            vertices[i0].normal += face_normal;
            vertices[i1].normal += face_normal;
            vertices[i2].normal += face_normal;
        }

        for(auto& v : vertices){
            if(!v.normal.near_zero()){
                v.normal = unit_vector(v.normal);
            }
        }
    }
};

#endif