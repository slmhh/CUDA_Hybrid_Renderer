#include "../../src/scene/scene.hpp"

#include <cstdio>
#include <cmath>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, \
            "FAIL line %d: %s\n", __LINE__, #expr); \
        return 1; \
    } \
} while (false)

static bool near(float a, float b) {
    return std::fabs(a - b) < 1e-5f;
}

int main() {

    scene world;

    solid_properties sphere;

    const auto a = world.add_solid("A", sphere);
    const auto b = world.add_solid("B", sphere);
    const auto c = world.add_solid("C", sphere);
    const auto d = world.add_solid("D", sphere);
    const auto e = world.add_solid("E", sphere);
    const auto f = world.add_solid("F", sphere);

    // 建立多分支场景树
    CHECK(world.set_parent(b, a));
    CHECK(world.set_parent(c, a));

    CHECK(world.set_parent(d, b));
    CHECK(world.set_parent(e, b));

    CHECK(world.set_parent(f, c));

    // 测试一：首次更新
    CHECK(world.update_world_transforms());

    auto stats = world.last_update_stats();

    CHECK(stats.hierarchy_rebuilt);
    CHECK(stats.visited_nodes == 6);
    CHECK(stats.local_recomputed == 6);
    CHECK(stats.world_recomputed == 6);

    // 测试二：静止场景不执行任何矩阵更新
    CHECK(world.update_world_transforms());

    stats = world.last_update_stats();

    CHECK(!stats.hierarchy_rebuilt);
    CHECK(stats.visited_nodes == 0);
    CHECK(stats.local_recomputed == 0);
    CHECK(stats.world_recomputed == 0);

    // 测试三：修改叶节点 D
    CHECK(world.set_position(d, {1, 0, 0}));

    CHECK(world.update_world_transforms());

    stats = world.last_update_stats();

    CHECK(!stats.hierarchy_rebuilt);
    CHECK(stats.local_recomputed == 1);
    CHECK(stats.world_recomputed == 1);

    CHECK(near(world.find(d)->world_position().x, 1));

    // 测试四：修改 B，影响 B、D、E
    CHECK(world.set_position(b, {10, 0, 0}));

    CHECK(world.update_world_transforms());

    stats = world.last_update_stats();

    CHECK(!stats.hierarchy_rebuilt);
    CHECK(stats.local_recomputed == 1);
    CHECK(stats.world_recomputed == 3);

    CHECK(near(world.find(b)->world_position().x, 10));
    CHECK(near(world.find(d)->world_position().x, 11));
    CHECK(near(world.find(e)->world_position().x, 10));

    // 另外一棵子树不应受到影响
    CHECK(near(world.find(c)->world_position().x, 0));
    CHECK(near(world.find(f)->world_position().x, 0));

    // 测试五：重复设置相同位置
    CHECK(world.set_position(b, {10, 0, 0}));

    CHECK(world.update_world_transforms());

    stats = world.last_update_stats();

    CHECK(stats.visited_nodes == 0);
    CHECK(stats.local_recomputed == 0);
    CHECK(stats.world_recomputed == 0);

    // 测试六：连续修改同一个对象
    CHECK(world.set_position(d, {2, 0, 0}));
    CHECK(world.set_position(d, {3, 0, 0}));
    CHECK(world.set_position(d, {4, 0, 0}));

    CHECK(world.update_world_transforms());

    stats = world.last_update_stats();

    CHECK(stats.local_recomputed == 1);
    CHECK(stats.world_recomputed == 1);

    CHECK(near(world.find(d)->world_position().x, 14));

    // 测试七：修改根节点，影响整棵树
    CHECK(world.set_position(a, {100, 0, 0}));

    CHECK(world.update_world_transforms());

    stats = world.last_update_stats();

    CHECK(!stats.hierarchy_rebuilt);
    CHECK(stats.local_recomputed == 1);
    CHECK(stats.world_recomputed == 6);

    CHECK(near(world.find(d)->world_position().x, 114));
    CHECK(near(world.find(f)->world_position().x, 100));

    // 测试八：改变父子关系
    CHECK(world.set_parent(d, c));

    CHECK(world.update_world_transforms());

    stats = world.last_update_stats();

    CHECK(stats.hierarchy_rebuilt);
    CHECK(stats.local_recomputed == 0);
    CHECK(stats.world_recomputed == 6);

    CHECK(near(world.find(d)->world_position().x, 104));

    // 测试九：添加新对象
    const auto g = world.add_solid("G", sphere);

    CHECK(world.update_world_transforms());

    stats = world.last_update_stats();

    CHECK(stats.hierarchy_rebuilt);
    CHECK(stats.local_recomputed == 1);
    CHECK(stats.world_recomputed == 7);

    // 测试十：删除对象，触发 Swap and Pop
    CHECK(world.remove(b));

    CHECK(world.update_world_transforms());

    stats = world.last_update_stats();

    CHECK(stats.hierarchy_rebuilt);
    CHECK(stats.world_recomputed == 6);

    CHECK(world.find(g) != nullptr);
    CHECK(world.find(e)->is_root());

    // E 已经脱离 B，恢复自身局部位置
    CHECK(near(world.find(e)->world_position().x, 0));

    // 测试十一：非法操作不能导致缓存失效
    CHECK(!world.set_parent(a, f));

    CHECK(world.update_world_transforms());

    stats = world.last_update_stats();

    CHECK(!stats.hierarchy_rebuilt);
    CHECK(stats.visited_nodes == 0);

    std::printf("Transform dirty flag tests passed.\n");

    return 0;
}