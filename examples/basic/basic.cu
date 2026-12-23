#include "../../src/geometry/ray.cuh"
#include "../../src/gpu/cuda/device_framebuffer.cuh"
#include "../../src/rendering/image_writer.cuh"

__device__ bool hit_sphere(const vec3& center,float radius,const ray& r){
    // 球心到射线起点的偏移。只接受射线前方的交点。
    vec3 oc = r.origin - center;
    float a = dot(r.direction,r.direction);
    float b = 2.0f * dot(oc,r.direction);
    float c = dot(oc,oc) - radius * radius;
    float disc = b * b - 4.0f * a * c;
    return a > 0 && disc >= 0 && (-b + sqrtf(disc)) > 0;
}

__global__ void render(float3* out,int W,int H){
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    int col = blockDim.y * blockIdx.y + threadIdx.y;

    if(row >= W || col >= H){
        return;
    }

    float u = ((float)row / W) * 2.0 - 1.0;
    float v = ((float)col / H) * 2.0 - 1.0;
    v = -v;
 
    ray r(vec3(0,0,0),vec3(u,v,-1));

    float3 color;
    if(hit_sphere(vec3(0,0,-1),0.5f,r)){
        color = make_float3(1,0,0);
    }
    else{
        color = make_float3(0,0,0);
    }
    out[col * W + row] = color;
}

int main(){
    int height = 256;
    int width = 256;

    device_framebuffer frame;
    std::string error;
    if(!frame.resize(width, height, error)){
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }

    // 启动算子计算每个像素的光线
    const int threadPerBlock = 16;
    dim3 block(threadPerBlock,threadPerBlock);
    dim3 grid((width + threadPerBlock - 1) / threadPerBlock,
               (height + threadPerBlock - 1) / threadPerBlock);
    render<<<grid,block>>>(frame.data(), width, height);
    const auto status = cudaGetLastError();
    std::vector<float3> pixels;
    if(status != cudaSuccess || !frame.download(pixels, error)){
        std::fprintf(stderr, "%s\n", status == cudaSuccess ? error.c_str() : cudaGetErrorString(status));
        return 1;
    }
    if (!write_ppm("results/main.ppm", pixels, width, height)) return 1;
    return 0;
}
