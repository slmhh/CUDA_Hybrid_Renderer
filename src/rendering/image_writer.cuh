#ifndef IMAGE_WRITER_CUH
#define IMAGE_WRITER_CUH

#include<cuda_runtime.h>
#include<cstdio>
#include<string>
#include<vector>
#include<cstddef>

inline bool write_ppm(
    const std::string& output_path,
    const std::vector<float3>& pixels,
    int width,
    int height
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
        const int red = static_cast<int>(255.99f * pixel.x);
        const int green = static_cast<int>(255.99f * pixel.y);
        const int blue = static_cast<int>(255.99f * pixel.z);
        
        std::fprintf(image_file,"%d %d %d\n",red,green,blue);
    }

    std::fclose(image_file);
    return true;
}


#endif