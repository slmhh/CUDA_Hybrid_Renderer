#include "../../src/rendering/path_tracer/path_trace_cache.hpp"
#include <cstdio>

int main() {
    using action = trace_action;
    auto model = math3d::mat4::identity();
    trace_request q{{4, 3, 6}, {0, -0.25f, 0}, 38, 1280, 720, {}};
    path_trace_cache cache;
    int failed = 0;
    auto check = [&](const char* name, action actual, action expected) {
        if (actual != expected) {
            std::fprintf(stderr, "[FAIL] %s\n", name);
            ++failed;
        }
    };

    check("cold start", cache.decide(model, q), action::rebuild);
    check("retry scene", cache.decide(model, q), action::rebuild);
    cache.scene_uploaded(model);
    check("first frame", cache.decide(model, q), action::render);
    cache.image_uploaded(q);
    check("still", cache.decide(model, q), action::reuse);
    check("profile", cache.decide(model, q, true), action::render);

    // 每次只改变一个参数，确保其他变化不会掩盖遗漏的缓存条件。
    auto changed = [&](const char* name, auto edit) {
        auto next = q;
        edit(next);
        check(name, cache.decide(model, next), action::render);
    };
    changed("eye", [](auto& v) { v.eye.x += 1; });
    changed("target", [](auto& v) { v.target.y += 1; });
    changed("FOV", [](auto& v) { v.fov_degrees += 1; });
    changed("width", [](auto& v) { ++v.width; });
    changed("height", [](auto& v) { ++v.height; });
    changed("spp", [](auto& v) { ++v.settings.spp; });
    changed("depth", [](auto& v) { ++v.settings.max_depth; });
    changed("scale", [](auto& v) { v.settings.resolution_scale *= 0.5f; });

    cache.invalidate_image();
    check("retry after failed upload", cache.decide(model, q), action::render);
    cache.image_uploaded(q);
    auto moved = model;
    moved.m[3][0] += 1;
    check("model change", cache.decide(moved, q, true), action::rebuild);
    cache.scene_uploaded(moved);
    check("old image invalid", cache.decide(moved, q), action::render);
    cache.image_uploaded(q);
    check("new image ready", cache.decide(moved, q), action::reuse);
    check("restore model", cache.decide(model, q), action::rebuild);
    if (!failed) std::puts("[PASS] path trace cache");
    return failed ? 1 : 0;
}
