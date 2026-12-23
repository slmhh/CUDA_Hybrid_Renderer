#include "../../src/core/app_state.hpp"
#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; \
} } while (false)

int main() {
    using K = key_code;
    using A = frame_action;
    app_state s(orbit_camera({4, 3, 6}, {0, -0.25f, 0}));
    auto tick = [&](input_frame f, int width = 640) {
        return s.update(f, 0.1f, math3d::radians(38), 360, width, 360);
    };
    auto press = [&](K key) {
        input_frame f{};
        f.keys_pressed[to_index(key)] = true;
        return tick(f);
    };
    auto hold = [&](K key) {
        input_frame f{};
        f.keys_down[to_index(key)] = true;
        return tick(f);
    };
    auto& q = s.cuda_settings;
    CHECK(!s.use_cuda() && s.vsync_enabled);
    CHECK(press(K::B) == A::draw && !s.benchmarking());
    CHECK(press(K::P) == A::draw);
    press(K::NUM_1);
    CHECK(q.spp == 8);
    input_frame mouse{};
    mouse.mouse_pressed[to_index(mouse_button::MIDDLE)] = true;
    for (int i = 1; i <= 4; ++i) {
        tick(mouse);
        CHECK(s.debug_mode == i % 4);
    }
    press(K::M);
    tick(mouse);
    CHECK(s.use_cuda() && s.debug_mode == 0);
    CHECK(press(K::P) == A::profile && tick({}) == A::draw);
    press(K::NUM_1); press(K::NUM_3); press(K::NUM_5);
    CHECK(q.spp == 4 && q.max_depth == 5 && q.resolution_scale == 0.25f);
    q = {1024, 32, 1.0f};
    press(K::NUM_2); press(K::NUM_4); press(K::NUM_6);
    CHECK(q.spp == 1024 && q.max_depth == 32 && q.resolution_scale == 1.0f);
    q = {1, 1, 0.25f};
    press(K::NUM_1); press(K::NUM_3); press(K::NUM_5);
    CHECK(q.spp == 1 && q.max_depth == 1 && q.resolution_scale == 0.25f);
    press(K::NUM_0);
    CHECK(q.spp == 8 && q.max_depth == 6 && q.resolution_scale == 0.5f);
    press(K::NUM_2); press(K::NUM_4); press(K::NUM_6);
    press(K::V); press(K::T); hold(K::UP);
    CHECK(!s.vsync_enabled && !s.tone_mapping_enabled && s.exposure_ev > 0);
    hold(K::DOWN); hold(K::A); hold(K::W); hold(K::Q); hold(K::RIGHT);
    CHECK(s.exposure_ev == 0 && s.model_position.x < 0 && s.model_position.z < 0);
    CHECK(s.model_rotation_y > 0 && s.model_scale > 1);
    hold(K::D); hold(K::S); hold(K::E); hold(K::LEFT);
    CHECK(s.model_position.x == 0 && s.model_position.z == 0 && s.model_rotation_y == 0);
    CHECK(std::abs(s.model_scale - 1) < 1e-5f);

    const auto eye = s.cam.position();
    mouse = {};
    mouse.cursor_dx = 24;
    mouse.mouse_down[0] = mouse.mouse_pressed[0] = true;
    tick(mouse);
    CHECK(s.cam.position().x == eye.x);
    mouse.mouse_pressed[0] = false;
    tick(mouse);
    CHECK(s.cam.position().x != eye.x);
    mouse.mouse_down[0] = false;
    mouse.mouse_down[1] = true;
    tick(mouse);
    CHECK(s.cam.target().x != 0);
    const auto distance = math3d::length(s.cam.position() - s.cam.target());
    mouse = {};
    mouse.scroll_dy = 1;
    tick(mouse);
    CHECK(math3d::length(s.cam.position() - s.cam.target()) < distance);
    hold(K::W); hold(K::RIGHT); press(K::R);
    CHECK(s.cam.position().x == eye.x && s.model_scale == 1 && s.model_position.z == 0);
    CHECK(s.tone_mapping_enabled && !s.vsync_enabled && s.use_cuda());

    // 使用非默认设置，确保取消和失败时真正恢复用户快照。
    auto restored = [&]() {
        return !s.benchmarking() && q.spp == 16 && q.max_depth == 7 && q.resolution_scale == 0.75f;
    };
    CHECK(press(K::B) == A::profile && s.benchmarking());
    press(K::M); press(K::V); hold(K::A); press(K::NUM_2);
    CHECK(s.use_cuda() && !s.vsync_enabled && s.model_position.x == 0 && q.spp == 1);
    CHECK(press(K::B) == A::cancelled && restored() && !s.vsync_enabled);
    press(K::V); press(K::B);
    CHECK(!s.vsync_enabled && tick({}, 800) == A::cancelled && restored() && s.vsync_enabled);
    press(K::B);
    CHECK(press(K::ESCAPE) == A::quit && restored() && s.vsync_enabled);
    press(K::B);
    s.cuda_failed();
    CHECK(!s.use_cuda() && restored() && s.vsync_enabled);
    press(K::M);
    for (int i = 0; i < 40; ++i) {
        CHECK((i == 0 ? press(K::B) : tick({})) == A::profile);
        path_trace_profile sample{};
        sample.total_ms = 10;
        CHECK(s.submit_sample(sample, 640, 360) == (i == 39));
    }
    CHECK(restored() && s.vsync_enabled && tick({}) == A::draw);
    press(K::M);
    CHECK(!s.use_cuda() && hold(K::ESCAPE) == A::quit);
    std::puts("[PASS] application controls and benchmark transitions");
}
