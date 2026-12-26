#include "../../src/scene/scene.hpp"

#include <cmath>
#include <cstdio>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, \
            "FAIL line %d: %s\n", __LINE__, #expr); \
        return 1; \
    } \
} while (false)

static bool near(float a, float b) {
    return std::fabs(a - b) < 1e-4f;
}

int main() {

    scene world;

    solid_properties sphere;

    const auto a = world.add_solid("A", sphere);
    const auto b = world.add_solid("B", sphere);
    const auto c = world.add_solid("C", sphere);

    CHECK(world.set_parent(b, a));

    // 测试一：首次计算
    CHECK(world.update_world_transforms());

    auto stats = world.last_update_stats();

    CHECK(stats.normal_recomputed == 3);
    CHECK(stats.normal_failed == 0);

    CHECK(world.find(a)->has_valid_normal_matrix());
    CHECK(world.find(b)->has_valid_normal_matrix());
    CHECK(world.find(c)->has_valid_normal_matrix());

    // 测试二：静止时复用缓存
    CHECK(world.update_world_transforms());

    stats = world.last_update_stats();

    CHECK(stats.normal_recomputed == 0);
    CHECK(stats.normal_failed == 0);

    // 测试三：父节点非均匀缩放
    CHECK(world.set_scale(a, {2, 1, 1}));

    CHECK(world.update_world_transforms());

    stats = world.last_update_stats();

    // A 和 B 需要重新计算，C 不受影响
    CHECK(stats.normal_recomputed == 2);
    CHECK(stats.normal_failed == 0);

    const scene_object* child = world.find(b);

    CHECK(child != nullptr);
    CHECK(child->has_valid_normal_matrix());

    // 验证子节点继承父节点的法线矩阵
    const auto& normal_mat =
        *child->normal_matrix();

    CHECK(near(normal_mat.at(0, 0), 0.5f));
    CHECK(near(normal_mat.at(1, 1), 1.0f));
    CHECK(near(normal_mat.at(2, 2), 1.0f));

    // 测试四：验证切线与法线正交
    const math3d::vec3 tangent(1, 1, 0);
    const math3d::vec3 normal(-1, 1, 0);

    const auto linear =
        math3d::linear_part(child->world_matrix());

    const auto transformed_tangent =
        linear * tangent;

    const auto transformed_normal =
        normal_mat * normal;

    CHECK(near(
        math3d::dot(
            transformed_tangent,
            transformed_normal
        ),
        0.0f
    ));

    // 测试五：父节点非均匀缩放与子节点旋转组合
    CHECK(world.set_rotation(b, {
        0,
        0,
        math3d::radians(37.0f)
    }));

    CHECK(world.update_world_transforms());

    stats = world.last_update_stats();

    CHECK(stats.normal_recomputed == 1);

    CHECK(child->has_valid_normal_matrix());

    const auto linear2 =
        math3d::linear_part(child->world_matrix());

    const auto& normal_mat2 =
        *child->normal_matrix();

    CHECK(near(
        math3d::dot(
            linear2 * tangent,
            normal_mat2 * normal
        ),
        0.0f
    ));

    // 测试六：父节点出现零缩放
    CHECK(world.set_scale(a, {1, 0, 1}));

    CHECK(world.update_world_transforms());

    stats = world.last_update_stats();

    CHECK(stats.normal_recomputed == 2);
    CHECK(stats.normal_failed == 2);

    // 父节点和子节点的法线矩阵都应该失效
    CHECK(!world.find(a)->has_valid_normal_matrix());
    CHECK(!world.find(b)->has_valid_normal_matrix());

    // 另一棵树不受影响
    CHECK(world.find(c)->has_valid_normal_matrix());

    // 测试七：恢复正常缩放
    CHECK(world.set_scale(a, {1, 1, 1}));

    CHECK(world.update_world_transforms());

    stats = world.last_update_stats();

    CHECK(stats.normal_recomputed == 2);
    CHECK(stats.normal_failed == 0);

    CHECK(world.find(a)->has_valid_normal_matrix());
    CHECK(world.find(b)->has_valid_normal_matrix());

    // 测试八：再次确认缓存生效
    CHECK(world.update_world_transforms());

    stats = world.last_update_stats();

    CHECK(stats.normal_recomputed == 0);

    std::printf("Normal matrix cache tests passed.\n");

    return 0;
}