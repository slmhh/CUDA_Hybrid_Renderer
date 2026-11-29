#ifndef MESH_CUH
#define MESH_CUH

#include<vector>
#include"vec3.cuh"
#include"triangle.cuh"

struct mesh{
    std::vector<point3> vertices;   // 顶点数据
    std::vector<int> indices;       // 顶点数组的下标，每三个索引为一个三角形

    bool valid() const{
        if(indices.size() % 3 != 0){
            return false;
        }

        for(int index : indices){
            if(index < 0 || static_cast<std::size_t>(index) >= vertices.size()){
                return false;
            }
        }
        return true;
    }

    size_t triangle_count() const {
        return indices.size() / 3;
    }
};

#endif