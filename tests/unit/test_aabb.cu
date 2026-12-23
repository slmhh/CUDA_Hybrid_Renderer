#include "../../src/geometry/aabb.cuh"

#include <cstdio>

// 保存测试结果，用于最终判断程序是否通过
struct test_stats {
    int passed = 0;
    int failed = 0;
};

// 对单条射线执行 AABB 求交并检查预期结果
void check_aabb(
    test_stats& stats,
    const char* name,
    const aabb& box,
    const ray& r,
    interval ray_t,
    bool expected
) {
    const bool actual = box.hit(r, ray_t);

    if (actual == expected) {
        ++stats.passed;

        std::printf("[PASS] %s\n", name);
    }
    else {
        ++stats.failed;

        std::printf(
            "[FAIL] %s | expected=%d, actual=%d\n",
            name,
            expected,
            actual
        );
    }
}

int main() {

    test_stats stats;

    // 建立以原点为中心、边长为 2 的单位测试包围盒
    const aabb box(
        point3(-1.0f, -1.0f, -1.0f),
        point3( 1.0f,  1.0f,  1.0f)
    );

    // 默认只检测射线正方向
    const interval forward(0.0f, infinity);

    // 1. 从正面射入包围盒
    check_aabb(
        stats, "Front hit", box,
        ray(point3(0, 0, 5), vec3(0, 0, -1)),
        forward, true
    );

    // 2. 射线背离包围盒
    check_aabb(
        stats, "Pointing away", box,
        ray(point3(0, 0, 5), vec3(0, 0, 1)),
        forward, false
    );

    // 3. 射线起点位于包围盒内部
    check_aabb(
        stats, "Origin inside", box,
        ray(point3(0, 0, 0), vec3(1, 0, 0)),
        forward, true
    );

    // 4. 沿负 X 方向射入，验证近远参数交换
    check_aabb(
        stats, "Negative direction", box,
        ray(point3(5, 0, 0), vec3(-1, 0, 0)),
        forward, true
    );

    // 5. 平行于 X 边界平面，且位于范围之外
    check_aabb(
        stats, "Parallel outside", box,
        ray(point3(2, 0, 5), vec3(0, 0, -1)),
        forward, false
    );

    // 6. 射线恰好沿包围盒表面运动
    check_aabb(
        stats, "On box surface", box,
        ray(point3(1, 0, 5), vec3(0, 0, -1)),
        forward, true
    );

    // 7. 射线恰好沿包围盒的一条棱运动
    check_aabb(
        stats, "Along box edge", box,
        ray(point3(1, 1, 5), vec3(0, 0, -1)),
        forward, true
    );

    // 8. 仅在 t=1 时接触包围盒的一条棱
    check_aabb(
        stats, "Single-point contact", box,
        ray(point3(-2, 0, 0), vec3(1, 1, 0)),
        forward, true
    );

    // 9. 极小但非零的方向分量，远距离后仍能进入
    check_aabb(
        stats, "Near-parallel direction", box,
        ray(point3(-2, 0, 0), vec3(1e-9f, 0, 0)),
        forward, true
    );

    // 10. 射线最大长度不足以到达包围盒
    check_aabb(
        stats, "Ray too short", box,
        ray(point3(0, 0, 5), vec3(0, 0, -1)),
        interval(0.0f, 3.0f), false
    );

    // 11. 射线区间刚好结束于包围盒表面
    check_aabb(
        stats, "Endpoint contact", box,
        ray(point3(0, 0, 5), vec3(0, 0, -1)),
        interval(0.0f, 4.0f), true
    );

    // 12. 无效的射线区间
    check_aabb(
        stats, "Invalid interval", box,
        ray(point3(0, 0, 5), vec3(0, 0, -1)),
        interval(10.0f, 1.0f), false
    );

    // 13. 空包围盒不允许命中
    check_aabb(
        stats, "Empty AABB", aabb::empty,
        ray(point3(0, 0, 5), vec3(1, 1, -1)),
        forward, false
    );

    // 汇总所有测试结果
    std::printf("\n========== AABB Tests ==========\n");

    std::printf("Passed: %d\n", stats.passed);
    std::printf("Failed: %d\n", stats.failed);

    // 任何一个测试失败，都向操作系统返回失败状态
    return stats.failed == 0 ? 0 : 1;
}