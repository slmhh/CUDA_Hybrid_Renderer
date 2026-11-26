#ifndef RAY_CUH
#define RAY_CUH

#include "vec3.cuh"

struct ray{
    vec3 origin,direction;
    __host__ __device__ ray(){}
    __host__ __device__ ray(const point3& _origin,const vec3& _direction) : origin(_origin),direction(_direction){}
    __host__ __device__ vec3 at(float t) const {
        return origin + t * direction;
    }
};
#endif