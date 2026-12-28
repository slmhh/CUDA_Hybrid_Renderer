#include "../../src/rendering/path_tracer/path_trace_cache.hpp"
#include <cstdio>

int main() {
    using action = trace_action;
    trace_request q{};
    q.frame.camera = scene_camera(scene_settings{}).snapshot(1280,720);
    path_trace_cache cache;
    int failed = 0;
    auto check = [&](const char* name, action actual, action expected) {
        if (actual != expected) {
            std::fprintf(stderr, "[FAIL] %s\n", name);
            ++failed;
        }
    };

    check("cold start", cache.decide(q), action::rebuild);
    check("retry scene", cache.decide(q), action::rebuild);
    cache.scene_uploaded(q.frame);
    check("first frame", cache.decide(q), action::render);
    cache.image_uploaded(q);
    check("still", cache.decide(q), action::reuse);
    check("profile", cache.decide(q, true), action::render);

    // 每次只改变一个参数，确保其他变化不会掩盖遗漏的缓存条件。
    auto changed = [&](const char* name, auto edit) {
        auto next = q;
        edit(next);
        check(name, cache.decide(next), action::render);
    };
    changed("eye", [](auto& v) { v.frame.camera.eye.x += 1; });
    changed("target", [](auto& v) { v.frame.camera.target.y += 1; });
    changed("FOV", [](auto& v) { v.frame.camera.lens.fov_degrees += 1; });
    changed("up", [](auto& v) { v.frame.camera.up.z += 0.1f; });
    changed("near", [](auto& v) { v.frame.camera.lens.near_plane += 1; });
    changed("far", [](auto& v) { v.frame.camera.lens.far_plane += 1; });
    auto raster_only = q;
    raster_only.frame.raster_ambient.x += 1;
    check("raster ambient",cache.decide(raster_only),action::reuse);
    changed("width", [](auto& v) { ++v.frame.camera.width; });
    changed("height", [](auto& v) { ++v.frame.camera.height; });
    changed("spp", [](auto& v) { ++v.settings.spp; });
    changed("depth", [](auto& v) { ++v.settings.max_depth; });
    changed("scale", [](auto& v) { v.settings.resolution_scale *= 0.5f; });

    cache.invalidate_image();
    check("retry after failed upload", cache.decide(q), action::render);
    cache.image_uploaded(q);
    // 版本不变，直接复用
    check(
        "same scene revision",
        cache.decide(q),
        action::reuse
    );

    ++q.frame.scene_revision;
    check("material only", cache.decide(q), action::update_materials);
    check("retry material upload", cache.decide(q), action::update_materials);
    cache.scene_uploaded(q.frame);
    check("material invalidates image", cache.decide(q), action::render);
    cache.image_uploaded(q);
    check("reuse after edit", cache.decide(q), action::reuse);

    // CPU 场景发生变化
    auto next_scene = q;

    ++next_scene.frame.scene_revision;
    ++next_scene.frame.geometry_revision;

    check(
        "scene revision changed",
        cache.decide(next_scene),
        action::rebuild
    );

    // 尚未上传，下一次仍然需要重建
    check(
        "scene upload pending",
        cache.decide(next_scene),
        action::rebuild
    );

    // 模拟上传成功
    cache.scene_uploaded(next_scene.frame);

    // GPU 场景已更新，但旧图像必须失效
    check(
        "scene uploaded but image stale",
        cache.decide(next_scene),
        action::render
    );

    // 模拟图像上传成功
    cache.image_uploaded(next_scene);

    check(
        "new scene ready",
        cache.decide(next_scene),
        action::reuse
    );

    // 强制性能测量时只重新渲染
    check(
        "profile unchanged scene",
        cache.decide(next_scene, true),
        action::render
    );

    // 模拟设备场景失效
    cache.invalidate_scene();

    check(
        "invalid device scene",
        cache.decide(next_scene),
        action::rebuild
    );
    if (!failed) std::puts("[PASS] path trace cache");
    return failed ? 1 : 0;
}
