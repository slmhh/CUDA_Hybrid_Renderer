#include "../../src/core/math3d.hpp"

#include <cmath>
#include <cstdio>

namespace {

int failures = 0;

void expect_near(
    const char* name,
    float actual,
    float expected,
    float eps = 1e-4f
) {
    const bool ok = std::fabs(actual - expected) <= eps;

    if (!ok) {
        std::printf(
            "[FAIL] %s: actual=%.6f expected=%.6f\n",
            name,
            actual,
            expected
        );
        ++failures;
    } else {
        std::printf("[ OK ] %s: %.6f\n", name, actual);
    }
}

} // namespace

int main() {
    using namespace math3d;

    // 1. 单位矩阵不改变向量。
    const mat4 identity = mat4::identity();
    const vec4 point(1.0f, 2.0f, 3.0f, 1.0f);
    const vec4 identity_point = identity * point;

    expect_near("identity.x", identity_point.x, 1.0f);
    expect_near("identity.y", identity_point.y, 2.0f);
    expect_near("identity.z", identity_point.z, 3.0f);
    expect_near("identity.w", identity_point.w, 1.0f);

    // 2. lookAt：相机位置变换到原点，注视点在正前方 -Z。
    const vec3 eye(0.0f, 0.0f, 3.0f);
    const vec3 center(0.0f, 0.0f, 0.0f);
    const vec3 up(0.0f, 1.0f, 0.0f);
    const mat4 view = look_at(eye, center, up);

    const vec4 eye_in_view = view * vec4(eye, 1.0f);
    expect_near("view eye.x", eye_in_view.x, 0.0f);
    expect_near("view eye.y", eye_in_view.y, 0.0f);
    expect_near("view eye.z", eye_in_view.z, 0.0f);
    expect_near("view eye.w", eye_in_view.w, 1.0f);

    const vec4 center_in_view = view * vec4(center, 1.0f);
    expect_near("view center.x", center_in_view.x, 0.0f);
    expect_near("view center.y", center_in_view.y, 0.0f);
    expect_near("view center.z", center_in_view.z, -3.0f);
    expect_near("view center.w", center_in_view.w, 1.0f);

    // 3. 透视投影：近平面 -> NDC -1，远平面 -> NDC +1。
    const float near_plane = 0.1f;
    const float far_plane = 100.0f;
    const mat4 proj = perspective(
        radians(90.0f),
        1.0f,
        near_plane,
        far_plane
    );

    const vec4 near_clip =
        proj * vec4(0.0f, 0.0f, -near_plane, 1.0f);
    expect_near(
        "near ndc.z",
        near_clip.z / near_clip.w,
        -1.0f
    );

    const vec4 far_clip =
        proj * vec4(0.0f, 0.0f, -far_plane, 1.0f);
    expect_near(
        "far ndc.z",
        far_clip.z / far_clip.w,
        1.0f
    );

    // 4. 宽高比：视口水平边缘的点应映射到 NDC x = 1。
    const float fov = radians(90.0f);
    const float aspect = 16.0f / 9.0f;
    const mat4 proj_aspect = perspective(
        fov,
        aspect,
        near_plane,
        far_plane
    );

    const float x_edge = std::tan(fov * 0.5f) * aspect;
    const vec4 edge_clip =
        proj_aspect * vec4(x_edge, 0.0f, -1.0f, 1.0f);

    expect_near(
        "aspect ndc.x",
        edge_clip.x / edge_clip.w,
        1.0f
    );

    if (failures == 0) {
        std::printf("ALL TESTS PASSED\n");
        return 0;
    }

    std::printf("%d TEST(S) FAILED\n", failures);
    return 1;
}