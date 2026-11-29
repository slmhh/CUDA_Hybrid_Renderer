#ifndef VERTEX_CUH
#define VERTEX_CUH

#include "vec3.cuh"

// 一个 Mesh 顶点保存空间位置和用于着色的法线。
struct vertex{
    point3 position;
    vec3 normal;

    __host__ __device__ vertex() : position(),normal(){}

    __host__ __device__ vertex(const point3& p) : position(p),normal(0.0f,0.0f,0.0f){}
};

#endif