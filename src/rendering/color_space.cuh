#ifndef COLOR_SPACE_CUH
#define COLOR_SPACE_CUH

#include <cuda_runtime.h>
#include <cmath>

__host__ __device__ inline float linear_to_srgb(float c){
    c = fmaxf(c,0.0f);

    if(c <= 0.0031308f){
        return 12.92f * c;
    }
    return 1.055f * powf(c,1.0f / 2.4f) - 0.055f;
}

#endif