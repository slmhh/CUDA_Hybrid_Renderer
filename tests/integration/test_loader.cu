#include "../../src/loading/mesh_converter.cuh"
#include "../../src/loading/material_converter.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "Line %d: %s failed (%s %s)\n", __LINE__, #expr, warning.c_str(), error.c_str()); \
    return 1; \
} } while (false)

// 在项目根目录运行。独立检查面材质编号、CPU 图片和上传后的 CUDA 视图。
int main() {
    const std::string model = "assets/models/nailong/big_nailong.obj";
    std::string warning, error;
    obj_mesh_source source;
    obj_mesh_data data;
    obj_material_texture_set gpu(0);
    std::vector<material> materials;
    CHECK(load_obj_source("assets/models/test_cube.obj", source, warning, error));
    CHECK(convert_obj_mesh(source, {}, data, error));
    CHECK(data.geometry.triangle_count() == 12 && source.materials.size() == 2);
    CHECK(source.materials[0].name == "warm" && source.materials[1].name == "cool");
    CHECK(data.triangle_material_ids.size() == 12);
    for (int face = 0; face < 12; ++face) CHECK(data.triangle_material_ids[face] == face / 6);
    CHECK(data.geometry.vertices.front().position.y == -1.0f);
    CHECK(source.materials[0].base_image && !source.materials[1].base_image);
    CHECK(source.materials[1].roughness == 0.6f);
    CHECK(upload_obj_material_textures(source.materials, gpu, error));
    CHECK(convert_obj_materials(source.materials, gpu, materials, error));
    CHECK(materials[0].image_pixels && !materials[1].use_image_texture);
    CHECK(std::fabs(materials[1].albedo.z - 0.85f) < 1e-6f);
    const auto& pixels = source.materials[0].base_image->pixels;
    std::vector<unsigned char> copy(pixels.size());
    CHECK(cudaMemcpy(copy.data(), materials[0].image_pixels, copy.size(),
                     cudaMemcpyDeviceToHost) == cudaSuccess && copy == pixels);
    std::puts("[PASS] Two cube materials, 6+6 triangles and unchanged RGBA rows");

    // 标准导入不能把高光指数或反射图自动当成 PBR 数据。
    CHECK(load_obj_source(model, source, warning, error));
    CHECK(source.materials.size() == 1 && source.materials[0].base_image);
    CHECK(!source.materials[0].roughness_image && !source.materials[0].metallic_image);
    CHECK(load_obj_source(model, source, warning, error, mtl_mapping::legacy_ns_reflection));
    CHECK(convert_obj_mesh(source, {-90, 34, 1.8f, -1.05f}, data, error));
    CHECK(data.geometry.triangle_count() == 40000 && source.materials.size() == 1);
    CHECK(std::count(data.triangle_material_ids.begin(), data.triangle_material_ids.end(), 0) == 40000);
    const auto& mat = source.materials[0];
    CHECK(mat.base_image && mat.roughness_image && mat.metallic_image);
    CHECK(mat.base_image->width == 2048 && mat.base_image->height == 2048);
    CHECK(upload_obj_material_textures(source.materials, gpu, error));
    CHECK(convert_obj_materials(source.materials, gpu, materials, error));
    CHECK(materials.size() == 1 && materials[0].image_pixels &&
          materials[0].roughness_pixels && materials[0].metallic_pixels);
    std::puts("[PASS] Standard and legacy MTL mapping, 40000 triangles");

    const auto old = mat.base_image;
    CHECK(!load_obj_source("assets/models/__missing__.obj", source, warning, error));
    CHECK(source.materials.size() == 1 && source.materials[0].base_image == old);
    std::puts("[PASS] Previous model survives failed import");
    return 0;
}
