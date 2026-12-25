#include "../../src/scene/scene.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, \
            "FAIL line %d: %s\n", __LINE__, #expr); \
        return 1; \
    } \
} while (false)

// 浮点数近似判断
static bool near(float a, float b) {
    return std::fabs(a - b) < 1e-4f;
}

// 检查对象的世界坐标
static bool check_position(
    const scene& world,
    object_id id,
    float x,
    float y,
    float z
) {
    const scene_object* object = world.find(id);

    if (object == nullptr) {
        return false;
    }

    const auto p = object->world_position();

    return near(p.x, x)
        && near(p.y, y)
        && near(p.z, z);
}

int main() {

    scene world;
    solid_properties sphere;

    // 测试一：空场景
    CHECK(world.update_world_transforms());

    // 故意先创建子节点，再创建父节点
    // 验证计算不依赖对象的存储顺序
    const object_id c = world.add_solid("C", sphere);
    const object_id b = world.add_solid("B", sphere);
    const object_id a = world.add_solid("A", sphere);

    const object_id d = world.add_solid("D", sphere);

    // 建立 A、B、C 三层父子关系
    CHECK(world.set_parent(b, a));
    CHECK(world.set_parent(c, b));

    // D 是另一棵树的根节点
    world.find(a)->local_transform.position = {10, 0, 0};
    world.find(b)->local_transform.position = {2, 0, 0};
    world.find(c)->local_transform.position = {1, 0, 0};

    world.find(d)->local_transform.position = {-5, 0, 0};

    // 测试二：多层平移
    CHECK(world.update_world_transforms());

    CHECK(check_position(world, a, 10, 0, 0));
    CHECK(check_position(world, b, 12, 0, 0));
    CHECK(check_position(world, c, 13, 0, 0));
    CHECK(check_position(world, d, -5, 0, 0));

    // 测试三：父节点旋转
    world.find(a)->local_transform.rotation.z =
        math3d::radians(90.0f);

    CHECK(world.update_world_transforms());

    CHECK(check_position(world, a, 10, 0, 0));
    CHECK(check_position(world, b, 10, 2, 0));
    CHECK(check_position(world, c, 10, 3, 0));

    // 测试四：父节点缩放
    world.find(a)->local_transform.scale = {2, 2, 2};

    CHECK(world.update_world_transforms());

    CHECK(check_position(world, b, 10, 4, 0));
    CHECK(check_position(world, c, 10, 6, 0));

    // 测试五：检查完整世界矩阵对方向向量的作用
    // 局部 X 方向经过两倍缩放和 Z 轴旋转后成为 (0,2,0)
    const auto direction =
        world.find(c)->world_matrix() *
        math3d::vec4(1, 0, 0, 0);

    CHECK(near(direction.x, 0.0f));
    CHECK(near(direction.y, 2.0f));
    CHECK(near(direction.z, 0.0f));
    CHECK(near(direction.w, 0.0f));

    // 测试六：将 B 重新挂到 D 下
    CHECK(world.set_parent(b, d));

    CHECK(world.update_world_transforms());

    CHECK(check_position(world, b, -3, 0, 0));
    CHECK(check_position(world, c, -2, 0, 0));

    // 测试七：解除父子关系
    CHECK(world.clear_parent(b));

    CHECK(world.update_world_transforms());

    CHECK(check_position(world, b, 2, 0, 0));
    CHECK(check_position(world, c, 3, 0, 0));

    // 测试八：删除父节点
    // 同时验证 Swap and Pop 后的下标映射
    CHECK(world.remove(b));

    CHECK(world.update_world_transforms());

    CHECK(world.find(c)->is_root());
    CHECK(check_position(world, c, 1, 0, 0));
    CHECK(check_position(world, d, -5, 0, 0));

    // 测试九：重复更新不能累计变换
    for (int i = 0; i < 100; ++i) {
        CHECK(world.update_world_transforms());
    }

    // 测试十：深链压力测试
    {
        scene chain;

        constexpr int node_count = 10000;

        std::vector<object_id> ids;

        ids.reserve(node_count);

        transform t;

        t.position = {1.0f, 0.0f, 0.0f};

        // 创建所有节点
        for (int i = 0; i < node_count; ++i) {

            ids.push_back(
                chain.add_solid("Node", sphere, t)
            );
        }

        // 从链的末尾向前建立父子关系
        for (int i = node_count - 1; i > 0; --i) {

            CHECK(chain.set_parent(
                ids[i],
                ids[i - 1]
            ));
        }

        // 非递归 DFS 更新世界矩阵
        CHECK(chain.update_world_transforms());

        CHECK(check_position(
            chain,
            ids.back(),
            static_cast<float>(node_count),
            0.0f,
            0.0f
        ));

        // 验证长链环检测
        CHECK(!chain.set_parent(
            ids.front(),
            ids.back()
        ));

        std::printf("Deep hierarchy test passed.\n");
    }

    CHECK(check_position(world, c, 1, 0, 0));
    CHECK(check_position(world, a, 10, 0, 0));

    std::printf("World transform tests passed.\n");

    return 0;
}