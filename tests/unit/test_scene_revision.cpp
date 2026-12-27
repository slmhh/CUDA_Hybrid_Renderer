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

    // 初始版本
    CHECK(world.revision() == 0);

    // 添加对象
    const auto a = world.add_solid("A", sphere);

    CHECK(world.revision() == 1);

    const auto b = world.add_solid("B", sphere);

    CHECK(world.revision() == 2);

    // 更新矩阵不应该增加版本
    CHECK(world.update_world_transforms());

    CHECK(world.revision() == 2);

    // 修改位置
    CHECK(world.set_position(a, {1, 0, 0}));

    CHECK(world.revision() == 3);

    // 重复赋值不会增加版本
    CHECK(world.set_position(a, {1, 0, 0}));

    CHECK(world.revision() == 3);

    // 修改旋转
    CHECK(world.set_rotation(a, {0, 1, 0}));

    CHECK(world.revision() == 4);

    // 修改缩放
    CHECK(world.set_scale(a, {2, 2, 2}));

    CHECK(world.revision() == 5);

    // 修改父节点
    CHECK(world.set_parent(b, a));

    CHECK(world.revision() == 6);

    // 重复设置父节点
    CHECK(world.set_parent(b, a));

    CHECK(world.revision() == 6);

    // 非法操作不会增加版本
    CHECK(!world.set_parent(a, b));

    CHECK(world.revision() == 6);

    // 修改可见性
    CHECK(world.set_visible(a, false));

    CHECK(world.revision() == 7);

    // 重复设置可见性
    CHECK(world.set_visible(a, false));

    CHECK(world.revision() == 7);

    // 更新并清除已有变换脏标记
    CHECK(world.update_world_transforms());

    CHECK(world.revision() == 7);

    // 修改材质
    CHECK(world.set_material(
        a,
        {0.8f, 0.2f, 0.1f},
        0.3f,
        0.9f
    ));

    CHECK(world.revision() == 8);

    // 材质变化不需要更新世界矩阵
    CHECK(world.update_world_transforms());

    CHECK(world.last_update_stats().visited_nodes == 0);

    // 重命名不影响渲染
    CHECK(world.rename(a, "New Name"));

    CHECK(world.revision() == 8);

    // 清除父子关系
    CHECK(world.clear_parent(b));

    CHECK(world.revision() == 9);

    // 删除对象
    CHECK(world.remove(a));

    CHECK(world.revision() == 10);

    // 重复删除
    CHECK(!world.remove(a));

    CHECK(world.revision() == 10);

    // 不存在的对象
    CHECK(!world.set_position(a, {2, 3, 4}));

    CHECK(world.revision() == 10);

    std::printf("Scene revision tests passed.\n");

    return 0;
}