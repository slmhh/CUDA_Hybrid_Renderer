#include "../../src/scene/transform.hpp"

#include <cmath>
#include <cstdio>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, \
            "FAIL line %d: %s\n", __LINE__, #expr); \
        return 1; \
    } \
} while (false)

// 浮点数近似相等判断
static bool near(float a, float b) {
    return std::fabs(a - b) < 1e-5f;
}

// 检查齐次坐标是否符合预期
static bool check_point(
    const math3d::vec4& p,
    float x,
    float y,
    float z,
    float w = 1.0f
) {
    return near(p.x, x)
        && near(p.y, y)
        && near(p.z, z)
        && near(p.w, w);
}

int main() {

    // 测试一：默认变换应为单位矩阵
    {
        transform t;

        const auto p =
            t.local_matrix() *
            math3d::vec4(1, 2, 3, 1);

        CHECK(check_point(p, 1, 2, 3));
    }

    // 测试二：平移
    {
        transform t;

        t.position = {10, 20, 30};

        const auto p =
            t.local_matrix() *
            math3d::vec4(1, 2, 3, 1);

        CHECK(check_point(p, 11, 22, 33));
    }

    // 测试三：非均匀缩放
    {
        transform t;

        t.scale = {2, 3, 4};

        const auto p =
            t.local_matrix() *
            math3d::vec4(1, 2, 3, 1);

        CHECK(check_point(p, 2, 6, 12));
    }

    // 测试四：绕 Y 轴旋转 90 度
    {
        transform t;

        t.rotation.y = math3d::radians(90.0f);

        const auto p =
            t.local_matrix() *
            math3d::vec4(1, 0, 0, 1);

        CHECK(check_point(p, 0, 0, -1));
    }

    // 测试五：组合 TRS 变换
    {
        transform t;

        t.position = {10, 0, 0};
        t.rotation.z = math3d::radians(90.0f);
        t.scale = {2, 2, 2};

        const auto p =
            t.local_matrix() *
            math3d::vec4(1, 0, 0, 1);

        CHECK(check_point(p, 10, 2, 0));
    }

    // 测试六：方向向量不受平移影响
    {
        transform t;

        t.position = {100, 200, 300};

        const auto direction =
            t.local_matrix() *
            math3d::vec4(1, 2, 3, 0);

        CHECK(check_point(direction, 1, 2, 3, 0));
    }

    // 测试七：验证多轴旋转顺序
    {
        transform t;

        t.rotation.x = math3d::radians(90.0f);
        t.rotation.y = math3d::radians(90.0f);

        const auto p =
            t.local_matrix() *
            math3d::vec4(0, 1, 0, 1);

        CHECK(check_point(p, 1, 0, 0));
    }

    std::printf("Transform tests passed.\n");

    return 0;
}