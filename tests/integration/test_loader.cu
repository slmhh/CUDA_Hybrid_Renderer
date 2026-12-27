#include "../../src/loading/mesh_converter.cuh"
#include "../../src/loading/material_converter.cuh"
#include "../../src/scene/mesh_library.cuh"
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
    {
        texture_library images;
        CHECK(!images.load("assets/textures/__missing__.png", error) && !error.empty());
        CHECK(images.size() == 0 && !images.find(0));
        const auto tex = images.load("assets/textures/nailoong.png", error);
        CHECK(tex && error.empty() && images.find(tex)->valid());
        CHECK(images.load("./assets/models/../textures/nailoong.png",error) == tex);
        CHECK(images.size() == 1 && !images.find(tex + 1));

        mesh_library resources;
        const std::string cube = "assets/models/test_cube.obj";
        const auto first = resources.load(cube,{},warning,error);
        CHECK(first && resources.textures().size() == 1);
        CHECK(!resources.load("assets/models/__missing__.obj",{},warning,error));
        CHECK(resources.load("assets/./models/test_cube.obj",{},warning,error) == first);
        CHECK(error.empty() && resources.size() == 1 && resources.materials().size() == 2);
        const auto second = resources.load("tests/fixtures/shared_texture.obj",{},warning,error);
        CHECK(second && second != first && resources.find(second)->geometry.triangle_count() == 1);
        CHECK(resources.find(second)->triangle_material_ids.front() == 2);
        const auto rotated = resources.load(cube,{0,30,0,0},warning,error);
        const auto legacy = resources.load(cube,{},warning,error,mtl_mapping::legacy_ns_reflection);
        CHECK(rotated && legacy && resources.size() == 4);
        CHECK(resources.textures().size() == 1 && resources.materials().size() == 8);
        const auto& shared = resources.materials().front().base_image;
        CHECK(shared && shared == resources.textures().find(1));
        for (const auto& mat : resources.materials()) {
            if (mat.name == "warm") CHECK(mat.base_image == shared);
        }
        obj_material_texture_set uploaded(0);
        CHECK(upload_obj_material_textures(resources.materials(),uploaded,error));
        CHECK(uploaded.cache.size() == 1);
        CHECK(uploaded.base_color[0].view().pixels == uploaded.base_color[2].view().pixels);
        std::puts("[PASS] 4 mesh variants, 1 CPU image, 1 CUDA allocation");
    }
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
