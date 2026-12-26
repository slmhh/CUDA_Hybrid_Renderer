#include "../../src/core/math3d.hpp"

#include <cmath>
#include <cstdio>
#include <random>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, \
            "FAIL line %d: %s\n", __LINE__, #expr); \
        return 1; \
    } \
} while (false)

using namespace math3d;

// 浮点数近似判断
static bool near(
    float a,
    float b,
    float eps = 1e-4f
) {
    return std::fabs(a - b) < eps;
}

// 判断矩阵是否接近单位矩阵
static bool is_identity(const mat3& m) {

    for (int i = 0; i < 3; ++i) {

        for (int j = 0; j < 3; ++j) {

            const float expected =
                (i == j) ? 1.0f : 0.0f;

            if (!near(m.at(i, j), expected)) {
                return false;
            }
        }
    }

    return true;
}

int main() {

    // 测试一：单位矩阵
    {
        const mat3 m = mat3::identity();

        CHECK(near(determinant(m), 1.0f));

        mat3 inv;

        CHECK(inverse(m, inv));

        CHECK(is_identity(inv));
    }

    // 测试二：矩阵转置
    {
        mat3 m;

        m.at(0, 1) = 2.0f;
        m.at(2, 0) = 5.0f;

        const mat3 t = transpose(m);

        CHECK(near(t.at(1, 0), 2.0f));
        CHECK(near(t.at(0, 2), 5.0f));
    }

    // 测试三：非均匀缩放矩阵求逆
    {
        const mat4 model = scale({2, 4, 8});

        const mat3 m = linear_part(model);

        CHECK(near(determinant(m), 64.0f));

        mat3 inv;

        CHECK(inverse(m, inv));

        CHECK(near(inv.at(0, 0), 0.5f));
        CHECK(near(inv.at(1, 1), 0.25f));
        CHECK(near(inv.at(2, 2), 0.125f));

        CHECK(is_identity(m * inv));
        CHECK(is_identity(inv * m));
    }

    // 测试四：平移不影响法线矩阵
    {
        const mat4 model =
            translate({100, 200, 300});

        mat3 normal_mat;

        CHECK(normal_matrix(model, normal_mat));

        CHECK(is_identity(normal_mat));
    }

    // 测试五：纯旋转矩阵的逆转置等于自身
    {
        const mat4 model =
            rotate_y(radians(45.0f));

        const mat3 rotation = linear_part(model);

        mat3 normal_mat;

        CHECK(normal_matrix(model, normal_mat));

        for (int i = 0; i < 3; ++i) {

            for (int j = 0; j < 3; ++j) {

                CHECK(near(
                    rotation.at(i, j),
                    normal_mat.at(i, j)
                ));
            }
        }
    }

    // 测试六：验证非均匀缩放后的正交性
    {
        const mat4 model = scale({2, 1, 1});

        const mat3 m = linear_part(model);

        const vec3 tangent(1, 1, 0);
        const vec3 normal(-1, 1, 0);

        CHECK(near(dot(tangent, normal), 0.0f));

        // 切线使用普通矩阵变换
        const vec3 transformed_tangent =
            m * tangent;

        // 错误的法线变换
        const vec3 wrong_normal =
            m * normal;

        // 验证直接使用模型矩阵会破坏正交性
        CHECK(near(
            dot(transformed_tangent, wrong_normal),
            -3.0f
        ));

        mat3 normal_mat;

        CHECK(normal_matrix(model, normal_mat));

        // 正确的法线变换
        const vec3 correct_normal =
            normal_mat * normal;

        CHECK(near(
            dot(transformed_tangent, correct_normal),
            0.0f
        ));
    }

    // 测试七：奇异矩阵
    {
        const mat4 model = scale({1, 0, 1});

        mat3 result = mat3::identity();

        CHECK(!normal_matrix(model, result));

        // 求逆失败时原结果应保持不变
        CHECK(is_identity(result));
    }

    // 测试八：极小但合法的等比例缩放
    {
        const mat4 model =
            scale({0.001f, 0.001f, 0.001f});

        mat3 result;

        CHECK(normal_matrix(model, result));

        CHECK(near(result.at(0, 0), 1000.0f, 0.01f));
        CHECK(near(result.at(1, 1), 1000.0f, 0.01f));
        CHECK(near(result.at(2, 2), 1000.0f, 0.01f));
    }

    // 测试九：镜像矩阵
    {
        const mat4 model = scale({-1, 1, 1});

        const mat3 m = linear_part(model);

        CHECK(near(determinant(m), -1.0f));

        mat3 result;

        CHECK(normal_matrix(model, result));

        CHECK(near(result.at(0, 0), -1.0f));
    }

    // 测试十：非均匀缩放与旋转组合
    {
        const mat4 model =
            scale({2, 3, 1}) *
            rotate_z(radians(45.0f));

        const mat3 m = linear_part(model);

        mat3 inv;

        CHECK(inverse(m, inv));

        CHECK(is_identity(m * inv));

        mat3 normal_mat;

        CHECK(normal_matrix(model, normal_mat));

        const vec3 tangent(1, 1, 0);
        const vec3 normal(-1, 1, 0);

        CHECK(near(
            dot(m * tangent, normal_mat * normal),
            0.0f
        ));
    }

    // 测试十一：随机对拍
    {
        // 固定种子，保证测试结果可复现
        std::mt19937 rng(2026);

        std::uniform_real_distribution<float>
            angle_dist(-180.0f, 180.0f);

        std::uniform_real_distribution<float>
            scale_dist(0.2f, 5.0f);

        std::uniform_real_distribution<float>
            value_dist(-1.0f, 1.0f);

        constexpr int test_count = 10000;

        int valid_count = 0;

        for (int i = 0; i < test_count; ++i) {

            // 随机旋转与非均匀缩放
            const mat4 model =
                rotate_x(radians(angle_dist(rng))) *
                rotate_y(radians(angle_dist(rng))) *
                scale({
                    scale_dist(rng),
                    scale_dist(rng),
                    scale_dist(rng)
                }) *
                rotate_z(radians(angle_dist(rng)));

            const mat3 m = linear_part(model);

            // 随机生成三角形的两条边
            const vec3 a{
                value_dist(rng),
                value_dist(rng),
                value_dist(rng)
            };

            const vec3 b{
                value_dist(rng),
                value_dist(rng),
                value_dist(rng)
            };

            const vec3 original_normal = cross(a, b);

            // 跳过接近退化的三角形
            if (length_squared(original_normal) < 1e-6f) {
                continue;
            }

            mat3 normal_mat;

            CHECK(normal_matrix(model, normal_mat));

            // 方法 A：逆转置矩阵
            const vec3 normal_a =
                normalize(normal_mat * original_normal);

            // 方法 B：变换两条边之后重新求叉积
            const vec3 normal_b =
                normalize(cross(m * a, m * b));

            const float cosine = dot(normal_a, normal_b);

            // 两个单位法线应该同向
            CHECK(near(cosine, 1.0f, 1e-4f));

            ++valid_count;
        }

        CHECK(valid_count > 9900);

        std::printf(
            "Random normal matrix tests passed: %d\n",
            valid_count
        );
    }

    std::printf("Normal matrix tests passed.\n");

    return 0;
}