#ifndef USEFUL_CUH
#define USEFUL_CUH

#include<cmath>
#include<random>
#include<cuda_runtime.h>
#include<curand_kernel.h>

// 常量
constexpr float infinity = 1e30f;
constexpr float pi = 3.1415926535897932385f;
constexpr float eps = 1e-3;

// 函数
__host__ __device__ inline float degrees_to_radians(float degrees){
    return degrees * pi / 180.0;
}

inline float random_float(){
    static std::uniform_real_distribution<float> distribution(0.0,1.0);
    static std::mt19937 generator;
    return distribution(generator);
}

inline float random_float(float min,float max){
    return min + (max - min) * random_float();
}

inline int random_int(int min,int max){
    return int(random_float(min,max + 1));
}

// 设备端用
__device__ inline float random_float(curandState* __restrict__ state){
    return curand_uniform(state);
}

__device__ inline float random_float(curandState* __restrict__ state,float min,float max){
    return min + (max - min) * curand_uniform(state);
}

__device__ inline int random_int(curandState* __restrict__ state,int min,int max){
    return int(random_float(state,min,max + 1));
}

// 头文件
#include"../../geometry/vec3.cuh"
#include"../../geometry/ray.cuh"
#include"../../geometry/interval.cuh"
#include"../../geometry/hitrecord.cuh"
#include"../../rendering/path_tracer/color.cuh"

#endif