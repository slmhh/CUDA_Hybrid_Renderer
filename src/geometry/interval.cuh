#ifndef INTERVAL_CUH
#define INTERVAL_CUH

#include"../gpu/cuda/useful.cuh"
#include <cmath>

struct interval{
    float min,max;
    static const interval empty,universe;
        
    __host__ __device__ interval(): min(+infinity),max(-infinity){}
    __host__ __device__ interval(float _min,float _max): min(_min),max(_max){}
    __host__ __device__ interval(const interval& a,const interval& b)
    :min(fmin(a.min,b.min)),max(fmax(a.max,b.max)){}
    
    __host__ __device__ float size() const{
        return max - min;
    }
    __host__ __device__ bool contains(float x) const {
        return min <= x && x <= max;
    }
    __host__ __device__ bool surrounds(float x) const{
        return min < x && x < max;
    }
    __host__ __device__ float clamp(float x) const {
        if(x < min) return min;
        if(x > max) return max;
        return x;
    }
    __host__ __device__ interval expand(float delta) const {
        float padding = delta / 2;
        return interval(min - padding,max + padding);
    }
};

inline const interval interval::empty    = interval(+infinity, -infinity);
inline const interval interval::universe = interval(-infinity, +infinity);
#endif