#include "../../src/scene/scene.hpp"
#include <cstdio>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); \
        return 1; \
    } \
} while (false)

int main(){
    scene world;
    CHECK(world.add_mesh("Invalid", invalid_mesh_id) == invalid_object_id);
    CHECK(world.revision() == 0 && world.size() == 0);

    transform parent, child;
    parent.position.x = 10;
    child.position.x = 2;
    const auto a = world.add_mesh("A", 7, parent);
    const auto b = world.add_mesh("B", 7, child);
    CHECK(a != b && world.revision() == 2);
    CHECK(world.find(a) && world.find(b));
    CHECK(world.find(a)->is_mesh() && !world.find(a)->is_solid());
    CHECK(world.find(a)->mesh_resource() == world.find(b)->mesh_resource());
    CHECK(!world.set_material(a, {1, 0, 0}, 0.5f, 0.0f));
    CHECK(world.revision() == 2);
    CHECK(world.set_parent(b, a));
    CHECK(world.update_world_transforms());
    CHECK(world.find(b)->world_position().x == 12);
    CHECK(world.set_visible(a, false));
    CHECK(!world.find(a)->is_renderable() && world.find(b)->is_renderable());
    CHECK(world.remove(a));
    CHECK(world.update_world_transforms());
    CHECK(world.find(b)->is_root() && world.find(b)->world_position().x == 2);
    CHECK(world.find(b)->mesh_resource() == 7);

    // 绕脚底旋转和缩放，局部原点的高度应保持在地面上。
    child.position.y = -1.05f;
    child.rotation.y = 0.7f;
    child.scale = {2, 2, 2};
    CHECK(world.set_local_transform(b, child));
    CHECK(world.update_world_transforms());
    const auto foot = world.find(b)->world_matrix() * math3d::vec4(0, 0, 0, 1);
    CHECK(foot.y == child.position.y);
    const auto revision = world.revision();
    CHECK(world.set_local_transform(b, child));
    CHECK(world.update_world_transforms());
    CHECK(world.revision() == revision && world.last_update_stats().world_recomputed == 0);
    child.scale.y = 0;
    CHECK(world.set_local_transform(b, child));
    CHECK(world.update_world_transforms());
    CHECK(!world.find(b)->is_renderable());
    return 0;
}
