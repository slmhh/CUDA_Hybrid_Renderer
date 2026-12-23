#include "offline_scene.cuh"
#include "../../src/gpu/cuda/useful.cuh"

int main(int argc, char** argv) {
    const bool smoke = argc == 2 && std::string(argv[1]) == "--smoke";
    if (argc != 1 && !smoke) {
        std::fprintf(stderr, "Usage: %s [--smoke]\n", argv[0]);
        return 2;
    }
    scene_builder scene;
    if (scene.add_sphere({0, -1000, 0}, 1000, make_lambertian({0.5f, 0.5f, 0.5f})) < 0)
        return 1;
    for (int a = -11; a < 11; a++) {
        for (int b = -11; b < 11; b++) {
            float choose_mat = random_float();
            point3 center(a + 0.9f * random_float(), 0.2f, b + 0.9f * random_float());

            if ((center - point3(4.0f, 0.2f, 0.0f)).length() > 0.9f) {
                material surface;
                if (choose_mat < 0.8f) {
                    vec3 albedo = vec3::random() * vec3::random();
                    surface = make_lambertian(albedo);
                } else if (choose_mat < 0.95f) {
                    vec3 albedo = vec3::random(0.5f, 1.0f);
                    float fuzz = random_float(0.0f, 0.5f);
                    surface = make_metal(albedo, fuzz);
                } else {
                    surface = make_dielectric(1.5f);
                }
                if (scene.add_sphere(center, 0.2f, surface) < 0) return 1;
            }
        }
    }

    // 三个大球
    if (scene.add_sphere({0, 1, 0}, 1, make_dielectric(1.5f)) < 0 ||
        scene.add_sphere({-4, 1, 0}, 1, make_lambertian({0.4f, 0.2f, 0.1f})) < 0 ||
        scene.add_sphere({4, 1, 0}, 1, make_metal({0.7f, 0.6f, 0.5f}, 0)) < 0) return 1;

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
    return render_example(scene, cam, 2024ULL,
                          smoke ? "results/smoke_spheres.ppm" : "results/final_main.ppm", smoke, true);
}
