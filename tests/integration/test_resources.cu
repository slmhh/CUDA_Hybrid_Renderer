#include "../../src/gpu/cuda/device_framebuffer.cuh"
#include "../../src/gpu/cuda/device_scene.cuh"
#include "../../src/loading/material_converter.cuh"
#include "../../src/loading/texture_loader.cuh"
#include <cstdio>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

template<class T>
constexpr bool single_owner = !std::is_copy_constructible_v<T> &&
    !std::is_copy_assignable_v<T> && std::is_nothrow_move_constructible_v<T> &&
    std::is_nothrow_move_assignable_v<T>;

static_assert(single_owner<device_buffer<int>> && single_owner<device_framebuffer>);
static_assert(single_owner<device_scene> && single_owner<device_texture>);
static_assert(single_owner<obj_material_texture_set>);

// 即使启用 NDEBUG 也执行检查，失败时输出具体表达式和 CUDA 错误。
#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "Line %d: %s failed (%s)\n", __LINE__, #expr, error.c_str()); \
    return 1; \
} } while (false)

int main() {
    std::string error;
    const int values[] = {3, 5, 8, 13};
    int host[4]{};
    for (int i = 0; i < 32; ++i) {
        device_buffer<int> a, b;
        CHECK(a.upload(nullptr, 0, error) && a.download(nullptr, 0, error));
        CHECK(a.upload(values, 4, error));
        auto* ptr = a.data();
        CHECK(a.upload(values, 2, error) && a.capacity() == 4 && a.data() == ptr);
        CHECK(!a.download(host, 1, error) && !a.upload(nullptr, 2, error));
        CHECK(!a.resize(std::numeric_limits<std::size_t>::max(), error));
        CHECK(a.data() == ptr && a.size() == 2);
        device_buffer<int> moved(std::move(a));
        CHECK(!a.data() && !a.size() && !a.capacity());
        CHECK(b.resize(8, error));
        b = std::move(moved);
        CHECK(!moved.data() && b.data() == ptr && b.download(host, 4, error));
        CHECK(host[0] == 3 && host[1] == 5);
        CHECK(a.resize(2, error) && b.resize(16, error));
        b.reset();
        b.reset();
        CHECK(!b.data() && b.capacity() == 0);
    }
    std::puts("[PASS] buffer reuse, moves, bounds and repeated release");

    device_framebuffer frame;
    CHECK(frame.resize(64, 32, error));
    auto* pixels = frame.data();
    CHECK(frame.resize(16, 8, error) && pixels == frame.data());
    CHECK(!frame.resize(0, 8, error) && frame.pixel_count() == 128);
    device_framebuffer target = std::move(frame);
    CHECK(!frame.width() && !frame.height() && target.data() == pixels);
    scene_builder scene;
    CHECK(scene.add_sphere(point3(0, 0, -2), 1, make_lambertian(color(1, 1, 1))) >= 0);
    CHECK(scene.build_acceleration());
    device_scene gpu, second;
    CHECK(gpu.upload(scene, error) && second.upload(scene, error));
    const auto* objects = gpu.view().objects;
    second = std::move(gpu);
    CHECK(!gpu.view().objects && !gpu.view().count && second.view().objects == objects);
    second.release();
    second.release();
    CHECK(!second.view().objects && !second.view().materials);
    std::puts("[PASS] framebuffer and scene ownership");

    // 从项目根目录运行。先加载成功，再模拟文件不存在和整组加载中途失败。
    const std::string dir = "assets/textures/";
    const std::string name = "nailoong.png";
    const std::string missing = "__missing_r9__.png";
    int channels = 0;
    device_texture texture;
    texture_channel_stats stats;
    CHECK(load_and_upload_rgba_texture(dir + name, texture, channels, &stats, error));
    auto old = texture.view();
    CHECK(old.pixels && old.width > 0 && old.height > 0);
    CHECK(!load_and_upload_rgba_texture(dir + missing, texture, channels, &stats, error));
    CHECK(!texture.upload(nullptr, 1, 1, error) && texture.view().pixels == old.pixels);
    device_texture moved = std::move(texture);
    CHECK(!texture.view().pixels && !texture.view().width && moved.view().pixels == old.pixels);
    const unsigned char rgba[] = {1, 2, 3, 4};
    CHECK(moved.upload(rgba, 1, 1, error) && moved.view().width == 1);
    std::puts("[PASS] texture replacement, move and failed reload");

    std::vector<obj_material> source(1);
    auto image = std::make_shared<image_data>();
    CHECK(load_rgba_image(dir + name, *image, error));
    source[0].base_image = image;
    obj_material_texture_set textures(1);
    CHECK(upload_obj_material_textures(source, textures, error));
    old = textures.base_color[0].view();
    source[0].roughness_image = std::make_shared<image_data>(); // 模拟不完整的 CPU 贴图
    CHECK(!upload_obj_material_textures(source, textures, error));
    CHECK(textures.base_color[0].view().pixels == old.pixels);
    unsigned char sample[4]{};
    CHECK(cudaMemcpy(sample, old.pixels, 4, cudaMemcpyDeviceToHost) == cudaSuccess);
    source[0].roughness_image = image;
    CHECK(upload_obj_material_textures(source, textures, error));
    CHECK(textures.cache.size() == 1 && textures.roughness[0].view().pixels == old.pixels);
    CHECK(textures.base_color[0].view().pixels == old.pixels);
    source[0].roughness_image.reset();
    CHECK(upload_obj_material_textures(source, textures, error));
    CHECK(!textures.roughness[0].view().pixels);
    textures.release();
    textures.release();
    CHECK(!textures.base_color[0].view().pixels && textures.cache.size() == 0);
    std::puts("[PASS] OBJ group rollback, reload and repeated release");
    return 0;
}
