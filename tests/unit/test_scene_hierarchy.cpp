#include "../../src/scene/scene.hpp"

#include <cstdio>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, \
            "FAIL line %d: %s\n", __LINE__, #expr); \
        return 1; \
    } \
} while (false)

int main() {

    scene world;
    solid_properties sphere;

    const object_id a = world.add_solid("A", sphere);
    const object_id b = world.add_solid("B", sphere);
    const object_id c = world.add_solid("C", sphere);
    const object_id d = world.add_solid("D", sphere);

    // 测试一：默认情况下所有对象都是根节点
    CHECK(world.find(a)->is_root());
    CHECK(world.find(b)->is_root());
    CHECK(world.find(c)->is_root());
    CHECK(world.find(d)->is_root());

    // 测试二：建立父子链
    CHECK(world.set_parent(b, a));
    CHECK(world.set_parent(c, b));
    CHECK(world.set_parent(d, c));

    CHECK(world.find(b)->parent_id() == a);
    CHECK(world.find(c)->parent_id() == b);
    CHECK(world.find(d)->parent_id() == c);

    CHECK(!world.find(b)->is_root());

    // 测试三：禁止自己成为自己的父节点
    CHECK(!world.set_parent(a, a));

    // 测试四：禁止形成二元环
    CHECK(!world.set_parent(b, c));

    // 测试五：禁止形成多节点环
    CHECK(!world.set_parent(a, d));

    // 非法操作不能破坏原有父子关系
    CHECK(world.find(a)->is_root());
    CHECK(world.find(b)->parent_id() == a);

    // 测试六：不存在的对象
    CHECK(!world.set_parent(999, a));
    CHECK(!world.set_parent(a, 999));

    // 测试七：重复设置相同父节点
    CHECK(world.set_parent(b, a));

    // 测试八：解除父子关系
    CHECK(world.clear_parent(c));

    CHECK(world.find(c)->is_root());

    // C 的子节点仍然属于 C
    CHECK(world.find(d)->parent_id() == c);

    // 测试九：合法换父节点
    CHECK(world.set_parent(c, a));

    CHECK(world.find(c)->parent_id() == a);

    // 测试十：删除父节点
    CHECK(world.remove(a));

    CHECK(world.find(a) == nullptr);

    // A 的直接子节点成为根节点
    CHECK(world.find(b)->is_root());
    CHECK(world.find(c)->is_root());

    // 更深层的父子关系保持不变
    CHECK(world.find(d)->parent_id() == c);

    // 测试十一：Swap and Pop 后映射正确
    CHECK(world.find(d)->id() == d);
    CHECK(world.find(d)->name == "D");

    CHECK(world.size() == 3);

    // 测试十二：删除后继续添加对象
    const object_id e = world.add_solid("E", sphere);

    CHECK(e != a);
    CHECK(world.find(e)->is_root());

    CHECK(world.set_parent(e, d));

    // 当前父链为 C、D、E
    CHECK(!world.set_parent(c, e));

    std::printf("Scene hierarchy tests passed.\n");

    return 0;
}