#include "../../src/geometry/ray.cuh"
#include<cstdio>

__device__ bool hit_sphere(const vec3& center,float radius,const ray& r){
    vec3 oc = r.direction - center;
    float a = dot(r.direction,r.direction);
    float b = 2.0f * dot(oc,r.direction);
    float c = dot(oc,oc) - radius * radius;
    float disc = b * b - 4.0f * a * c;
    return disc > 0.0f;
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

    size_t bytes = height * width * sizeof(float3);

    float3* d_out;
    cudaMalloc(&d_out,bytes);

    // 启动算子计算每个像素的光线
    const int threadPerBlock = 16;
    dim3 block(threadPerBlock,threadPerBlock);
    dim3 grid((width + threadPerBlock - 1) / threadPerBlock,
               (height + threadPerBlock - 1) / threadPerBlock);
    render<<<grid,block>>>(d_out,width,height);
    cudaDeviceSynchronize();

    // 将device的计算结果搬运到host
    float3* h_out = new float3[width * height];
    cudaMemcpy(h_out,d_out,bytes,cudaMemcpyDeviceToHost);

    // 输出ppm图像
    FILE* file = fopen("./main.ppm","w");
    fprintf(file,"P3\n%d %d\n255\n",width,height);
    for(int y = 0;y < height;y++){
        printf("Scanlines remaining: %d\n",height - y);
        for(int x = 0;x < width;x++){
            float3 c = h_out[y * width + x];

            int r = int(255.99 * c.x);
            int g = int(255.99 * c.y);
            int b = int(255.99 * c.z);
            fprintf(file,"%d %d %d\n",r,g,b);
        }
    }
    fclose(file);

    // 释放资源
    cudaFree(d_out);
    delete[] h_out;
    printf("\rDone\n");
    return 0;
}