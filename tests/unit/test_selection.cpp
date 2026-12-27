#include "../../src/editor/object_controls.hpp"
#include <cstdio>

#define CHECK(expr) do { \
    if (!(expr)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } \
} while (false)

int main() {
    scene world;
    selection pick;
    CHECK(!pick.select_next(world) && !pick.valid(world));
    transform floor;
    floor.scale = {8, 1, 8};
    const auto a = world.add_solid("Floor", {}, floor);
    CHECK(pick.select_next(world) && pick.selected_id() == a);
    CHECK(pick.select_next(world) && pick.selected_id() == a);
    const auto b = world.add_mesh("Main", 1);
    const auto c = world.add_mesh("Mini", 1);
    CHECK(world.set_visible(c, false));
    const auto version = world.revision();
    CHECK(!pick.select(world, invalid_object_id) && pick.selected_id() == a);
    CHECK(pick.select_next(world) && pick.selected_id() == b);
    CHECK(pick.select_next(world) && pick.selected_id() == c);
    CHECK(pick.select_next(world) && pick.selected_id() == a);
    CHECK(world.revision() == version);

    object_controls editor(world, b);
    using K = key_code;
    auto press = [&](K k) {
        input_frame frame{};
        frame.keys_pressed[to_index(k)] = true;
        editor.update(world, frame, 0.1f);
    };
    auto hold = [&](std::initializer_list<K> keys, float dt) {
        input_frame frame{};
        for (K key : keys) frame.keys_down[to_index(key)] = true;
        editor.update(world, frame, dt);
    };
    hold({K::A, K::D, K::W, K::S, K::E, K::Q, K::LEFT, K::RIGHT}, 1);
    CHECK(world.revision() == version);
    hold({K::A, K::W, K::Q, K::RIGHT}, 1);
    const auto moved = world.find(b)->local_transform();
    CHECK(moved.position.x == -2 && moved.position.z == -2);
    CHECK(moved.rotation.y > 0 && moved.scale.x == 2);
    CHECK(world.find(c)->local_transform().position.x == 0);
    CHECK(world.revision() == version + 1);
    hold({K::D, K::S, K::E, K::LEFT}, 1);
    CHECK(world.find(b)->local_transform().position.x == 0);
    CHECK(world.find(b)->local_transform().rotation.y == 0);
    CHECK(world.find(b)->local_transform().scale.x == 1);
    press(K::TAB);
    CHECK(editor.selected().selected_id() == c);
    press(K::H);
    CHECK(world.find(c)->visible);
    press(K::TAB);
    CHECK(editor.selected().selected_id() == a);
    hold({K::RIGHT}, 1);
    CHECK(world.find(a)->local_transform().scale.x == 16);
    CHECK(world.find(a)->local_transform().scale.y == 2);
    hold({K::RIGHT}, 10);
    CHECK(world.find(a)->local_transform().scale.x == 40);
    hold({K::LEFT}, 10);
    CHECK(std::abs(world.find(a)->local_transform().scale.x - 0.8f) < 1e-5f);
    press(K::R);
    CHECK(world.find(a)->local_transform().scale.x == 8 && !world.find(c)->visible);
    CHECK(editor.selected().selected_id() == b);
    const auto restored = world.revision();
    press(K::R);
    CHECK(world.revision() == restored);

    // 扩容、删除后重新按 ID 查找，避免借用旧地址。
    CHECK(pick.select(world, b));
    for (int i = 0; i < 128; ++i) world.add_mesh("Extra", 1);
    CHECK(pick.selected_object(world) == world.find(b));
    CHECK(world.remove(b) && !pick.valid(world));
    CHECK(pick.select_next(world) && pick.selected_id() == a);
    press(K::R);
    CHECK(editor.selected().selected_id() == a);
    pick.clear();
    CHECK(!pick.valid(world));
    return 0;
}
