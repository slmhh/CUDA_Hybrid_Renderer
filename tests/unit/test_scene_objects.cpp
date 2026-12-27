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

int main() {
    scene world;

    // 测试空场景
    CHECK(world.empty());
    CHECK(world.size() == 0);

    // 球体的几何类型与材质属性
    solid_properties sphere{
        solid_type::sphere,
        {0.8f, 0.2f, 0.1f},
        0.5f,
        0.0f
    };

    // 球体 B 的初始空间变换
    transform initial_transform;
    initial_transform.position = {10.0f, 0.0f, 0.0f};
    initial_transform.rotation.z = math3d::radians(90.0f);
    initial_transform.scale = {2.0f, 2.0f, 2.0f};

    // A 使用默认变换
    const object_id id1 = world.add_solid("Sphere A", sphere);

    // B 使用指定变换
    const object_id id2 = world.add_solid("Sphere B", sphere, initial_transform);

    CHECK(world.size() == 2);
    CHECK(id1 != id2);
    CHECK(id1 != invalid_object_id);

    // 测试查找对象
    const scene_object* object = world.find(id1);

    CHECK(object != nullptr);
    CHECK(object->name == "Sphere A");
    CHECK(object->visible);

    // 测试修改对象
    CHECK(world.set_visible(id1, false));
    CHECK(world.set_position(id1, {5.0f, 0.0f, 0.0f}));

    CHECK(!world.find(id1)->visible);
    CHECK(world.find(id1)->local_transform().position.x == 5.0f);

    // 测试对象是否正确保存初始变换
    const scene_object* object_b = world.find(id2);

    CHECK(object_b != nullptr);
    CHECK(object_b->local_transform().position.x == 10.0f);
    CHECK(object_b->local_transform().scale.x == 2.0f);

    // 测试两个对象的变换是否独立
    CHECK(object->local_transform().position.x == 5.0f);
    CHECK(object_b->local_transform().position.x == 10.0f);

    // 测试通过 SceneObject 获取局部矩阵
    const math3d::mat4 model = object_b->local_transform().local_matrix();

    // 初始顶点 (1,0,0)
    // 缩放后为 (2,0,0)
    // 旋转后为 (0,2,0)
    // 平移后为 (10,2,0)
    const math3d::vec4 p = model * math3d::vec4(1, 0, 0, 1);

    CHECK(std::fabs(p.x - 10.0f) < 1e-5f);
    CHECK(std::fabs(p.y - 2.0f) < 1e-5f);
    CHECK(std::fabs(p.z) < 1e-5f);

    // 修改外部传入的 Transform
    initial_transform.position.x = 999.0f;

    // Scene 中保存的是独立副本，不应受到影响
    CHECK(object_b->local_transform().position.x == 10.0f);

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