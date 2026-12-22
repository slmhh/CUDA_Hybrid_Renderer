#pragma once

#include <cuda_runtime.h>

inline constexpr float infinity = 1e30f;
inline constexpr float pi = 3.1415926535897932385f;
inline constexpr float eps = 1e-3;

__host__ __device__ inline float degrees_to_radians(float degrees){
    return degrees * pi / 180.0;
}
