#include "../../src/gpu/cuda/useful.cuh"
#include "../../src/rendering/path_tracer/camera.cuh"
#include "../../src/rendering/path_tracer/integrator.cuh"
#include "../../src/geometry/hittable_list.cuh"
#include "../../src/acceleration/bvh_builder.cuh"
#include<cstdio>
#include<chrono>

__global__ void render(float3* __restrict__ out,camera cam,hittable_list world,unsigned long long seed){
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    int col = blockDim.y * blockIdx.y + threadIdx.y;

    if(row >= cam.image_width || col >= cam.image_height){
        return;
    }

    int pixel_index = col * cam.image_width + row;
 
    curandState state;
    curand_init(seed,pixel_index,0,&state);

    color pixel_color(0.0f, 0.0f, 0.0f);
    for(int s = 0;s < cam.samples_per_pixel;s++){
        ray r = cam.get_ray(row,col,&state);
        pixel_color += trace_path(r,world,{},cam.max_depth,&state);
    }

    float scale = 1.0f / cam.samples_per_pixel;
    float r = sqrtf(fmaxf(0.0f,pixel_color.x * scale));
    float g = sqrtf(fmaxf(0.0f,pixel_color.y * scale));
    float b = sqrtf(fmaxf(0.0f,pixel_color.z * scale));

    out[pixel_index] = make_float3(fminf(r, 0.999f),fminf(g, 0.999f),fminf(b,0.999f));
}

int main(){
    auto start_time = std::chrono::steady_clock::now();
    // ===================== 场景 =====================
    std::vector<shape> h_shapes;
    std::vector<material> h_materials;

    // 地面
    h_materials.push_back(make_lambertian(color(0.5f,0.5f,0.5f)));
    h_shapes.push_back(make_sphere(point3(0.0f, -1000.0f, 0.0f), 1000.0f,0));

    // 随机生成 400个小球
    for (int a = -11; a < 11; a++) {
        for (int b = -11; b < 11; b++) {
            float choose_mat = random_float();
            point3 center(a + 0.9f * random_float(), 0.2f, b + 0.9f * random_float());

            if ((center - point3(4.0f, 0.2f, 0.0f)).length() > 0.9f) {
                if (choose_mat < 0.8f) {
                    vec3 albedo = vec3::random() * vec3::random();
                    h_materials.push_back(make_lambertian(albedo));
                } else if (choose_mat < 0.95f) {
                    vec3 albedo = vec3::random(0.5f, 1.0f);
                    float fuzz = random_float(0.0f, 0.5f);
                    h_materials.push_back(make_metal(albedo, fuzz));
                } else {
                    h_materials.push_back(make_dielectric(1.5f));
                }
                int mat_idx = (int)h_materials.size() - 1;
                h_shapes.push_back(make_sphere(center, 0.2f, mat_idx));
            }
        }
    }

    // 三个大球
    h_materials.push_back(make_dielectric(1.5f));
    h_shapes.push_back(make_sphere(point3(0.0f, 1.0f, 0.0f), 1.0f, (int)h_materials.size() - 1));

    h_materials.push_back(make_lambertian(color(0.4f, 0.2f, 0.1f)));
    h_shapes.push_back(make_sphere(point3(-4.0f, 1.0f, 0.0f), 1.0f, (int)h_materials.size() - 1));

    h_materials.push_back(make_metal(color(0.7f, 0.6f, 0.5f), 0.0f));
    h_shapes.push_back(make_sphere(point3(4.0f, 1.0f, 0.0f), 1.0f, (int)h_materials.size() - 1));

    // ====================== bvh =======================

    std::vector<aabb> bboxes;
    for(const auto& s : h_shapes){
        bboxes.push_back(shape_bbox(s,nullptr));
    }

    std::vector<bvh_node> h_bvh;
    h_bvh.reserve(h_shapes.size() * 2);
    build_bvh(h_bvh,h_shapes,bboxes,nullptr,0,(int)h_shapes.size());
    // ===================== 传到设备 =====================
    shape* d_shapes;
    material* d_materials;
    bvh_node* d_bvh;
    cudaMalloc(&d_shapes,    h_shapes.size()    * sizeof(shape));
    cudaMalloc(&d_materials, h_materials.size() * sizeof(material));
    cudaMalloc(&d_bvh,h_bvh.size() * sizeof(bvh_node));
    cudaMemcpy(d_bvh,h_bvh.data(),h_bvh.size() * sizeof(bvh_node),cudaMemcpyHostToDevice);
    cudaMemcpy(d_shapes,    h_shapes.data(),    h_shapes.size()    * sizeof(shape),    cudaMemcpyHostToDevice);
    cudaMemcpy(d_materials, h_materials.data(), h_materials.size() * sizeof(material), cudaMemcpyHostToDevice);

    hittable_list world;
    world.objects        = d_shapes;
    world.materials      = d_materials;
    world.count          = (int)h_shapes.size();
    world.material_count = (int)h_materials.size();
    world.bvh_nodes      = d_bvh;
    world.bvh_count      = (int)h_bvh.size();

    printf("Scene: %d shapes, %d materials\n", world.count, world.material_count);

    // ===================== 相机 =====================
    camera cam;
    cam.aspect_ratio      = 16.0f / 9.0f;
    cam.image_width       = 1200;
    cam.samples_per_pixel = 500;
    cam.max_depth         = 50;
    cam.vfov              = 20.0f;
    cam.lookfrom          = point3(13.0f, 2.0f, 3.0f);
    cam.lookat            = point3(0.0f, 0.0f, 0.0f);
    cam.vup               = point3(0.0f, 1.0f, 0.0f);
    cam.defocus_angle     = 0.6f;
    cam.focus_dist        = 10.0f;
    cam.initialize();

    int width = cam.image_width;
    int height = cam.image_height;
    printf("Image: %d x %d, samples: %d, depth: %d\n",width, height, cam.samples_per_pixel, cam.max_depth);

    // ===================== 启动内核 =====================
    size_t bytes = height * width * sizeof(float3);
    float3* d_out;
    cudaMalloc(&d_out,bytes);

    // 启动算子计算每个像素的光线
    const int threadPerBlockX = 16,threadPerBlockY = 16;
    dim3 block(threadPerBlockX,threadPerBlockY);
    dim3 grid((width + threadPerBlockX - 1) / threadPerBlockX,
               (height + threadPerBlockY - 1) / threadPerBlockY);
    
    render<<<grid,block>>>(d_out,cam,world,2024ULL);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();
    
    printf("Scanlines done.\n");

    // ===================== 拷回 + 写 PPM =====================
    // 将device的计算结果搬运到host
    float3* h_out = new float3[width * height];
    cudaMemcpy(h_out,d_out,bytes,cudaMemcpyDeviceToHost);

    // 输出ppm图像
    FILE* file = fopen("./final_main.ppm","w");
    fprintf(file,"P3\n%d %d\n255\n",width,height);
    for(int y = 0;y < height;y++){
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
    cudaFree(d_shapes);
    cudaFree(d_materials);
    cudaFree(d_out);
    cudaFree(d_bvh);
    delete[] h_out;

    auto end_time = std::chrono::steady_clock::now();
    double total = std::chrono::duration<double>(end_time - start_time).count();
    printf("Total program time: %.3f s\n",total);

    printf("\rDone\n");
    return 0;
}