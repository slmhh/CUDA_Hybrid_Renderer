#ifndef HITRECORD_CUH
#define HITRECORD_CUH

#include"../gpu/cuda/useful.cuh"
#include"ray.cuh"
#include"interval.cuh"

struct hit_record{
    point3 p;
    vec3 normal;
    int material_index;
    float t;
    bool front_face;

    __host__ __device__ void set_face_normal(const ray& r,const vec3 & outward_normal){
        // 设置法线方向
        // 注意：outward_normal参数必须是单位向量
        front_face = dot(r.direction,outward_normal) < 0;
        normal = front_face ? outward_normal : -outward_normal;
    }
};
#endif
