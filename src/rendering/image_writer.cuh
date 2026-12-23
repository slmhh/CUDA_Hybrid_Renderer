#ifndef IMAGE_WRITER_CUH
#define IMAGE_WRITER_CUH

#include "color_space.cuh"

#include<cuda_runtime.h>
#include<cstdio>
#include<string>
#include<vector>
#include<cstddef>
#include<algorithm>

inline int linear_to_ppm_channel(float linear_value){
    const float srgb_value = linear_to_srgb(linear_value);
    const float display_value = std::clamp(srgb_value,0.0f,1.0f);
    return static_cast<int>(255.99f * display_value);
}

// 各示例可显式选择通道编码，默认输入为线性 HDR，输出为 sRGB。
using ppm_encoder = int (*)(float);
inline bool write_ppm(
    const std::string& output_path,
    const std::vector<float3>& pixels,
    int width,
    int height,
    ppm_encoder encode = linear_to_ppm_channel
){
    if(width <= 0 || height <= 0 || pixels.size() != static_cast<size_t>(width) * height){
        return false;
    }

    FILE* image_file = std::fopen(output_path.c_str(),"w");
    if(image_file == nullptr){
        return false;
    }

    std::fprintf(image_file,"P3\n%d %d\n255\n",width,height);

    for(const float3& pixel: pixels){
        const int red = encode(pixel.x);
        const int green = encode(pixel.y);
        const int blue = encode(pixel.z);

        std::fprintf(image_file,"%d %d %d\n",red,green,blue);
    }

    const bool failed = std::ferror(image_file) != 0;
    return std::fclose(image_file) == 0 && !failed;
}


#endif
