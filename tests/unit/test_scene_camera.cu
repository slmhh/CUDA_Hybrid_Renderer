#include "../../src/scene/scene.hpp"
#include "../../src/rendering/path_tracer/preview_camera.cuh"
#include "../../src/rendering/path_tracer/path_trace_cache.hpp"
#include <cstdio>
#include <limits>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; \
} } while (false)

// 把 CUDA 采样平面上的像素中心投回 OpenGL NDC，纵坐标从图像顶部开始计数。
static bool aligned(const camera_frame& view, const camera& cam, int x, int y) {
    const auto p = cam.pixel00_loc + float(x) * cam.pixel_delta_u + float(y) * cam.pixel_delta_v;
    const auto vp = view.projection() * view.view();
    const auto clip = vp * math3d::vec4(p.x, p.y, p.z, 1);
    const float expected_x = 2 * (x + 0.5f) / cam.image_width - 1;
    const float expected_y = 1 - 2 * (y + 0.5f) / cam.image_height;
    const auto dir = p - cam.camera_center;
    const float forward = dot(dir,-cam.w);
    return std::fabs(clip.x / clip.w - expected_x) < 2e-5f &&
           std::fabs(clip.y / clip.w - expected_y) < 2e-5f &&
           std::fabs(forward * cam.primary_interval.min - view.lens.near_plane) < 2e-5f &&
           std::fabs(forward * cam.primary_interval.max - view.lens.far_plane) < 2e-4f;
}

int main() {
    scene_settings settings;
    settings.lens = {52, 0.25f, 80};
    settings.raster_ambient = {0.2f,0.3f,0.4f};
    scene world(settings);
    CHECK(world.add_light("Lamp",{}));
    scene_frame f{};
    CHECK(!world.prepare_frame(0,720,f));
    CHECK(world.prepare_frame(1281,721,f));
    CHECK(f.light.enabled() && f.raster_ambient.y == 0.3f);
    const auto version = f.scene_revision;
    auto& control = world.active_camera();
    CHECK(!control.set_lens({180,1,2}));
    CHECK(!control.set_lens({40,2,1}));
    CHECK(!control.set_lens({40,0,1}));
    CHECK(!control.set_lens({std::numeric_limits<float>::quiet_NaN(),1,2}));
    CHECK(control.lens().fov_degrees == 52);
    camera cam;
    CHECK(make_preview_camera(f.camera,{},cam));
    CHECK(cam.image_width == 641 && cam.image_height == 361);
    CHECK(aligned(f.camera,cam,0,0));
    CHECK(aligned(f.camera,cam,640,360));
    CHECK(aligned(f.camera,cam,320,180));

    path_trace_cache cache;
    cache.scene_uploaded(version);
    cache.image_uploaded({f,{}});
    control.rotate(50,20);
    control.pan(40,20,721);
    control.dolly(1);
    CHECK(control.set_lens({65,0.2f,90}));
    CHECK(world.prepare_frame(1281,721,f));
    CHECK(f.scene_revision == version && world.last_update_stats().world_recomputed == 0);
    CHECK(cache.decide({f,{}}) == trace_action::render);
    CHECK(world.prepare_frame(901,1601,f) && make_preview_camera(f.camera,{},cam));
    CHECK(aligned(f.camera,cam,cam.image_width-1,0));
    CHECK(world.prepare_frame(5120,2880,f) && make_preview_camera(f.camera,{},cam));
    CHECK(cam.image_width == 1920 && cam.image_height == 1080);
    control.reset();
    CHECK(world.prepare_frame(1281,721,f));
    CHECK(cache.decide({f,{}}) == trace_action::reuse);
    CHECK(world.prepare_frame(1,1,f) && make_preview_camera(f.camera,{},cam));
    CHECK(cam.image_width == 1 && cam.image_height == 1 && aligned(f.camera,cam,0,0));
    return 0;
}
