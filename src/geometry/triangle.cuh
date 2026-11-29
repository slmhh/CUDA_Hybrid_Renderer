#ifndef TRIANGLE_CUH
#define TRIANGLE_CUH

#include "hitrecord.cuh"
#include "vertex.cuh"
#include "aabb.cuh"

struct triangle{
    int i0;
    int i1;
    int i2;
    int material_index;
};

// 使用 Möller–Trumbore 算法判断射线是否命中三角形
__host__ __device__ inline bool hit_triangle(const triangle& tri,const vertex* vertices,const ray& r,interval ray_t,hit_record& rec){
    const vertex& vertex0 = vertices[tri.i0];
    const vertex& vertex1 = vertices[tri.i1];
    const vertex& vertex2 = vertices[tri.i2];
    
    const point3& v0 = vertex0.position;
    const point3& v1 = vertex1.position;
    const point3& v2 = vertex2.position;

    const vec3 E1 = v1 - v0;
    const vec3 E2 = v2 - v0;
    const vec3 S  = r.origin - v0;

    const vec3 H = cross(r.direction,E2);
    const float a = dot(H,E1);
    // a < eps,三角形退化或者射线平行三角形
    if(fabs(a) < 1e-8f){
        return false;
    }

    const vec3 Q = cross(S,E1);
    const float f = 1.0f / a;  

    const float u = f * dot(H,S);
    if(u < 0.0f || u > 1.0f){
        return false;
    }

    const float v = f * dot(Q,r.direction);
    if(v < 0.0f || u + v > 1.0f){
        return false;
    }

    const float t = f * dot(Q,E2);
    if(t <= ray_t.min || t >= ray_t.max){
        return false;
    }

    // Möller–Trumbore 的 u、v 分别是顶点 1、2 的权重,剩余权重属于顶点 0，三者之和为 1。
    const float w0 = 1.0f - u - v;
    rec.uv.x = w0 * vertex0.uv.x + u * vertex1.uv.x + v * vertex2.uv.x;
    rec.uv.y = w0 * vertex0.uv.y + u * vertex1.uv.y + v * vertex2.uv.y;
    rec.t = t;
    rec.p = r.at(t);
    rec.material_index = tri.material_index;

    const vec3 outward_normal = unit_vector(cross(E1,E2));
    rec.set_face_normal(r,outward_normal);

    vec3 interpolated_normal = (1.0f - u - v) * vertex0.normal + u * vertex1.normal + v * vertex2.normal;
    // 顶点法线尚未生成或插值退化时，退回几何法线。
    if(interpolated_normal.near_zero()){
        interpolated_normal = outward_normal;
    }
    else{
        interpolated_normal = unit_vector(interpolated_normal);
    }

    // 保证着色法线与三角形几何法线处于同一半球
    if(dot(interpolated_normal,outward_normal) < 0.0f){
        interpolated_normal = -interpolated_normal;
    }
    rec.normal = rec.front_face ? interpolated_normal : -interpolated_normal;
    return true;
}

// 计算三角形的层次包围盒
__host__ __device__ inline aabb triangle_bbox(const triangle& tri,const vertex* vertices){
    const point3& v0 = vertices[tri.i0].position;
    const point3& v1 = vertices[tri.i1].position;
    const point3& v2 = vertices[tri.i2].position;

    const float min_x = fminf(v0.x,fminf(v1.x,v2.x));
    const float min_y = fminf(v0.y,fminf(v1.y,v2.y));
    const float min_z = fminf(v0.z,fminf(v1.z,v2.z));

    const float max_x = fmaxf(v0.x,fmaxf(v1.x,v2.x));
    const float max_y = fmaxf(v0.y,fmaxf(v1.y,v2.y));
    const float max_z = fmaxf(v0.z,fmaxf(v1.z,v2.z));

    return aabb(point3(min_x,min_y,min_z),point3(max_x,max_y,max_z));
}

#endif