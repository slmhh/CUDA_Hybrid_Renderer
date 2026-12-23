#include "offline_scene.cuh"
#include "../../src/loading/mesh_converter.cuh"
#include "../../src/loading/texture_loader.cuh"
#include "../../src/loading/material_converter.cuh"

int main(int argc, char** argv) {
    const bool smoke = argc == 2 && std::string(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) {
        std::fprintf(stderr, "Usage: %s [--smoke]\n", argv[0]);
        return 2;
    }
    obj_mesh_source source;
    obj_mesh_data data;
    device_texture ground;
    obj_material_texture_set textures{0};
    std::string warning, error;
    int channels = 0;
    if (!load_obj_source("../../assets/models/test_cube.obj", source, warning, error) ||
        !convert_obj_mesh(source, {}, data, error) ||
        !load_and_upload_rgba_texture("../../assets/textures/nailoong.png", ground, channels, nullptr, error) ||
        !upload_obj_material_textures(source.materials, textures, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    if (!warning.empty()) std::fprintf(stderr, "%s\n", warning.c_str());

    // 保持这个回归场景的 Lambertian 材质。MTL 的 Kd 也是透明纹理的底色。
    scene_builder scene;
    const auto image = ground.view();
    const int fallback = scene.add_material(make_lambertian({0.75f, 0.32f, 0.16f}));
    const int floor_id = scene.add_material(make_image_lambertian(image.pixels, image.width, image.height));
    std::vector<int> materials;
    for (size_t i = 0; i < source.materials.size(); ++i) {
        const auto& kd = source.materials[i].base_color;
        const auto tex = textures.base_color[i].view();
        const color base(kd[0], kd[1], kd[2]);
        material surface = tex.pixels ? make_image_lambertian(tex.pixels, tex.width, tex.height)
                                      : make_lambertian(base);
        surface.albedo = base;
        materials.push_back(scene.add_material(surface));
    }
    auto& ids = data.triangle_material_ids;
    for (int& id : ids)
        id = id >= 0 && static_cast<size_t>(id) < materials.size() ? materials[id] : fallback;

    // 地面沿 +Y 绕序追加，两个三角形共用同一张地面纹理。
    auto corner = [](float x, float z) {
        vertex v(point3(x, -1.05f, z));
        v.normal = {0, 1, 0};
        v.uv = make_float2(x > 0 ? 1.f : 0.f, z > 0 ? 1.f : 0.f);
        return v;
    };
    data.geometry.append_quad(corner(-8, -8), corner(-8, 8), corner(8, 8), corner(8, -8));
    ids.insert(ids.end(), 2, floor_id);
    if (!scene.add_mesh(data.geometry, ids) ||
        scene.add_sphere({-2.25f, -0.60f, 0}, 0.45f, make_metal({0.72f, 0.82f, 0.95f}, 0.04f)) < 0 ||
        scene.add_sphere({2.10f, -0.72f, 0.2f}, 0.33f, make_dielectric(1.5f)) < 0 ||
        scene.add_sphere({0, -0.68f, 2}, 0.37f, make_lambertian({0.22f, 0.65f, 0.30f})) < 0)
        return 1;

    camera cam;
    cam.aspect_ratio = 16.0f / 9.0f;
    cam.image_width = 1960;
    cam.samples_per_pixel = 96;
    cam.max_depth = 16;
    cam.vfov = 38.0f;
    cam.lookfrom = point3(4.0f, 3.0f, 6.0f);
    cam.lookat = point3(0.0f, -0.25f, 0.0f);
    cam.vup = point3(0.0f, 1.0f, 0.0f);
    cam.defocus_angle = 0.0f;
    cam.focus_dist = 7.5f;
    return render_example(scene, cam, 2026ULL,
                          smoke ? "results/smoke_cube.ppm" : "results/triangle_mesh_path_trace.ppm",
                          smoke, false);
}
