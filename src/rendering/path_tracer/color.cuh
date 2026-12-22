#ifndef COLOR_CUH
#define COLOR_CUH

#include "../../geometry/vec3.cuh"
#include "../../geometry/interval.cuh"
#include<iostream>

using color = vec3;

__host__ inline float linear_to_gamma(float linear_component){
    if(linear_component > 0){
        return sqrtf(linear_component);
    }
    return 0;
}

__host__ inline void write_color(std::ostream& out,const color& pixel_color){
    out << int(255.999 * pixel_color.x) << ' '
        << int(255.999 * pixel_color.y) << ' '
        << int(255.999 * pixel_color.z) << '\n';
}

__host__ inline void write_color(std::ostream& out,const color& pixel_color,int samples_per_pixel){
    float r = pixel_color.x;
    float g = pixel_color.y;
    float b = pixel_color.z;

    float scale = 1.0 / samples_per_pixel;
    r *= scale;
    g *= scale;
    b *= scale;

    // 变换到伽马空间
    r = linear_to_gamma(r);
    g = linear_to_gamma(g);
    b = linear_to_gamma(b);

    static const interval intensity(0.000,0.999);
    out << int(256 * intensity.clamp(r)) << ' '
        << int(256 * intensity.clamp(g)) << ' '
        << int(256 * intensity.clamp(b)) << '\n';
}
#endif