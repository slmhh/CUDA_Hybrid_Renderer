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

    // 测试空场景
    CHECK(world.empty());
    CHECK(world.size() == 0);

    // 创建一个球体
    solid_object sphere{
        solid_type::sphere,
        {0.0f, 0.0f, 0.0f},
        {1.0f, 1.0f, 1.0f},
        {0.8f, 0.2f, 0.1f},
        0.5f,
        0.0f
    };

    // 测试添加对象
    const object_id id1 = world.add_solid("Sphere A", sphere);
    const object_id id2 = world.add_solid("Sphere B", sphere);

    CHECK(world.size() == 2);
    CHECK(id1 != id2);
    CHECK(id1 != invalid_object_id);

    // 测试查找对象
    scene_object* object = world.find(id1);

    CHECK(object != nullptr);
    CHECK(object->name == "Sphere A");
    CHECK(object->visible);

    // 测试修改对象
    object->visible = false;
    object->solid.position.x = 5.0f;

    CHECK(!world.find(id1)->visible);
    CHECK(world.find(id1)->solid.position.x == 5.0f);

    // 测试删除对象
    CHECK(world.remove(id1));
    CHECK(world.size() == 1);
    CHECK(world.find(id1) == nullptr);

    // 删除其他对象后，剩余对象的 ID 应保持有效
    CHECK(world.find(id2) != nullptr);
    CHECK(world.find(id2)->name == "Sphere B");

    // 重复删除应返回 false
    CHECK(!world.remove(id1));

    // 新对象不应复用刚刚删除的 ID
    const object_id id3 = world.add_solid("Sphere C", sphere);

    CHECK(id3 != id1);
    CHECK(id3 != id2);

    // 测试 const 查询接口
    const scene& readonly_world = world;

    CHECK(readonly_world.find(id3) != nullptr);
    CHECK(readonly_world.objects().size() == 2);

    std::printf("Scene object tests passed.\n");

    return 0;
}