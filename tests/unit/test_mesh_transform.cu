#include "../../src/scene/scene_transform.cuh"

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

    mesh geometry;

    // 创建一个测试顶点
    vertex v(point3(1, 1, 0));

    v.normal = vec3(-1, 1, 0);

    v.uv = make_float2(0.25f, 0.75f);

    geometry.vertices.push_back(v);

    // X 轴放大两倍，再平移
    const math3d::mat4 model =
        math3d::translate({10, 0, 0}) *
        math3d::scale({2, 1, 1});

    CHECK(transform_mesh(geometry, model));

    const vertex& result = geometry.vertices[0];

    // 验证位置
    CHECK(near(result.position.x, 12.0f));
    CHECK(near(result.position.y, 1.0f));
    CHECK(near(result.position.z, 0.0f));

    // 正确法线应该为 normalize(-0.5, 1, 0)
    CHECK(near(
        result.normal.x,
        -1.0f / std::sqrt(5.0f)
    ));

    CHECK(near(
        result.normal.y,
        2.0f / std::sqrt(5.0f)
    ));

    CHECK(near(result.normal.z, 0.0f));

    // 变换后的切向量为 (2,1,0)
    // 验证法线仍然与切向量正交
    CHECK(near(
        2.0f * result.normal.x +
        result.normal.y,
        0.0f
    ));

    // 验证 UV 不会受到空间变换影响
    CHECK(near(result.uv.x, 0.25f));
    CHECK(near(result.uv.y, 0.75f));

    // 验证奇异矩阵被拒绝
    const auto singular =
        math3d::scale({1, 0, 1});

    CHECK(!transform_mesh(geometry, singular));

    // 失败时不应破坏原有顶点
    CHECK(near(geometry.vertices[0].position.x, 12.0f));
    CHECK(near(geometry.vertices[0].position.y, 1.0f));

    std::printf("Mesh transform tests passed.\n");

    return 0;
}