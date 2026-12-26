#ifndef CORE_MATH3D_HPP
#define CORE_MATH3D_HPP

#include <cmath>
#include <algorithm>
#include <limits>

namespace math3d {
    struct vec3 {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;

        constexpr vec3() = default;
        constexpr vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    };

    inline constexpr vec3 operator+(const vec3& a, const vec3& b) {
        return vec3(a.x + b.x, a.y + b.y, a.z + b.z);
    }

    inline constexpr vec3 operator-(const vec3& a, const vec3& b) {
        return vec3(a.x - b.x, a.y - b.y, a.z - b.z);
    }

    inline constexpr vec3 operator-(const vec3& v) {
        return vec3(-v.x, -v.y, -v.z);
    }

    inline constexpr vec3 operator*(const vec3& v, float s) {
        return vec3(v.x * s, v.y * s, v.z * s);
    }

    inline constexpr vec3 operator*(float s, const vec3& v) {
        return v * s;
    }

    inline constexpr vec3 operator/(const vec3& v, float s) {
        return v * (1.0f / s);
    }

    inline constexpr float dot(const vec3& a, const vec3& b) {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }

    inline constexpr vec3 cross(const vec3& a, const vec3& b) {
        return vec3(
            a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x
        );
    }

    inline constexpr float length_squared(const vec3& v) {
        return dot(v, v);
    }

    inline float length(const vec3& v) {
        return std::sqrt(length_squared(v));
    }

    inline vec3 normalize(const vec3& v) {
        const float len = length(v);
        if (len <= 0.0f) {
            return vec3(0.0f, 0.0f, 0.0f);
        }
        return v / len;
    }

    struct vec4 {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
        float w = 0.0f;

        constexpr vec4() = default;

        constexpr vec4(float x_, float y_, float z_, float w_)
            : x(x_), y(y_), z(z_), w(w_) {}

        constexpr vec4(const vec3& v, float w_)
            : x(v.x), y(v.y), z(v.z), w(w_) {}
    };

    struct mat3{
        float m[3][3] = {};

        static mat3 identity() {
            mat3 result;

            result.m[0][0] = 1.0f;
            result.m[1][1] = 1.0f;
            result.m[2][2] = 1.0f;

            return result;
        }

        float& at(int row, int col) {
            return m[col][row];
        }

        float at(int row, int col) const {
            return m[col][row];
        }

        vec3 column(int col) const {
            return vec3(
                m[col][0],
                m[col][1],
                m[col][2]
            );
        }

        void set_column(int col, const vec3& v) {
            m[col][0] = v.x;
            m[col][1] = v.y;
            m[col][2] = v.z;
        }
    };

    inline vec3 operator*(const mat3& m, const vec3& v) {
        return
            m.column(0) * v.x +
            m.column(1) * v.y +
            m.column(2) * v.z;
    }

    inline mat3 operator*(const mat3& a, const mat3& b) {
        mat3 result;
        for(int col = 0;col < 3;col++){
            result.set_column(
                col,
                a * b.column(col)
            );
        }
        return result;
    }
    inline mat3 transpose(const mat3& m) {
        mat3 result;
        for(int row = 0;row < 3;row++){
            for(int col = 0;col < 3;col++){
                result.at(row,col) = m.at(col,row);
            }
        }

        return result;
    }

    // 三阶矩阵的行列式 det(A) = a · (b × c)
    inline float determinant(const mat3& m) {
        const vec3 a = m.column(0);
        const vec3 b = m.column(1);
        const vec3 c = m.column(2);

        return dot(a, cross(b, c));
    }

    inline float matrix_one_norm(const mat3& m) {
        float result = 0.0f;
        for(int col = 0;col < 3;col++){
            const vec3 v = m.column(col);
            const float sum =
                std::fabs(v.x) +
                std::fabs(v.y) +
                std::fabs(v.z);
            result = std::max(result, sum);
        }
        return result;
    }

    inline bool inverse_transpose(const mat3& m,mat3& result) {
        float max_abs = 0.0f;
        for(int row = 0;row < 3;row++){
            for(int col = 0;col < 3;col++){
                const float value = m.at(row, col);
                if(!std::isfinite(value)){
                    return false;
                }

                max_abs = std::max(max_abs,std::fabs(value));
            }
        }

        if(max_abs == 0.0f){
            return false;
        }

        mat3 normalized;

        for(int row = 0;row < 3;row++){
            for(int col = 0;col < 3;col++){
                normalized.at(row,col) = m.at(row, col) / max_abs;
            }
        }

        const vec3 a = normalized.column(0);
        const vec3 b = normalized.column(1);
        const vec3 c = normalized.column(2);

        const vec3 bc = cross(b,c);
        const vec3 ca = cross(c,a);
        const vec3 ab = cross(a,b);

        const float det = dot(a,bc);

        if(det == 0.0f){
            return false;
        }

        mat3 cofactor;

        cofactor.set_column(0,bc);
        cofactor.set_column(1,ca);
        cofactor.set_column(2,ab);

        // B 的逆矩阵等于 adj(B) / det(B)
        const float norm_product =
            matrix_one_norm(normalized) *
            matrix_one_norm(transpose(cofactor));

        // 对过于病态的矩阵拒绝求逆
        constexpr float tolerance =
            32.0f * std::numeric_limits<float>::epsilon();

        if(std::fabs(det) <= tolerance * norm_product){
            return false;
        }

        // 恢复原始矩阵的尺度
        // M^(-T) = B^(-T) / max_abs
        const float factor = (1.0f / det) / max_abs;

        if(!std::isfinite(factor)){
            return false;
        }

        mat3 candidate;

        candidate.set_column(0,bc * factor);
        candidate.set_column(1,ca * factor);
        candidate.set_column(2,ab * factor);

        // 防止最终结果发生浮点溢出
        for(int row = 0;row < 3;row++){
            for(int col = 0;col < 3;col++){
                if(!std::isfinite(candidate.at(row,col))){
                    return false;
                }
            }
        }
        result = candidate;

        return true;
    }

    inline bool inverse(const mat3& m,mat3& result){
        mat3 inverse_transposed;
        if(!inverse_transpose(m,inverse_transposed)){
            return false;
        }
        result = transpose(inverse_transposed);
        return true;
    }

    struct mat4 {
        // 列主序：m[col][row]，与 OpenGL 的默认矩阵布局一致。
        float m[4][4] = {};

        static mat4 identity() {
            mat4 result;
            result.m[0][0] = 1.0f;
            result.m[1][1] = 1.0f;
            result.m[2][2] = 1.0f;
            result.m[3][3] = 1.0f;
            return result;
        }

        float& at(int row, int col) {
            return m[col][row];
        }

        float at(int row, int col) const {
            return m[col][row];
        }
    };

    // C = A * B
    inline mat4 operator*(const mat4& a, const mat4& b) {
        mat4 result;

        for (int col = 0; col < 4; ++col) {
            for (int row = 0; row < 4; ++row) {
                float sum = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    sum += a.m[k][row] * b.m[col][k];
                }
                result.m[col][row] = sum;
            }
        }

        return result;
    }

    inline vec4 operator*(const mat4& m, const vec4& v) {
        return vec4(
            m.m[0][0] * v.x + m.m[1][0] * v.y +
                m.m[2][0] * v.z + m.m[3][0] * v.w,

            m.m[0][1] * v.x + m.m[1][1] * v.y +
                m.m[2][1] * v.z + m.m[3][1] * v.w,

            m.m[0][2] * v.x + m.m[1][2] * v.y +
                m.m[2][2] * v.z + m.m[3][2] * v.w,

            m.m[0][3] * v.x + m.m[1][3] * v.y +
                m.m[2][3] * v.z + m.m[3][3] * v.w
        );
    }

    // 提取四阶仿射变换矩阵左上角的 3×3 部分
    inline mat3 linear_part(const mat4& m){
        mat3 result;
        for(int row = 0;row < 3;row++){
            for(int col = 0;col < 3;col++){
                result.at(row,col) = m.at(row,col);
            }
        }
        return result;
    }

    inline bool normal_matrix(const mat4& model,mat3& result){
        return inverse_transpose(
            linear_part(model),
            result
        );
    }

    inline float radians(float degrees) {
        constexpr float pi = 3.14159265358979323846f;
        return degrees * pi / 180.0f;
    }

    // 平移矩阵
    inline mat4 translate(const vec3& offset){
        mat4 result = mat4::identity();

        result.at(0,3) = offset.x;
        result.at(1,3) = offset.y;
        result.at(2,3) = offset.z;
        
        return result;
    }

    // 缩放矩阵
    inline mat4 scale(const vec3& factors){
        mat4 result = mat4::identity();

        result.at(0,0) = factors.x;
        result.at(1,1) = factors.y;
        result.at(2,2) = factors.z;
        
        return result;
    }

    // 绕 x 轴旋转
    inline mat4 rotate_x(float angle){
        mat4 result = mat4::identity();
        
        const float c = std::cos(angle);
        const float s = std::sin(angle);

        result.at(1,1) = c;
        result.at(1,2) = -s;
        result.at(2,1) = s;
        result.at(2,2) = c;

        return result;
    }

    // 绕 y 轴旋转
    inline mat4 rotate_y(float angle){
        mat4 result = mat4::identity();
        
        const float c = std::cos(angle);
        const float s = std::sin(angle);

        result.at(0,0) = c;
        result.at(0,2) = s;
        result.at(2,0) = -s;
        result.at(2,2) = c;

        return result;
    }

    // 绕 z 轴旋转
    inline mat4 rotate_z(float angle){
        mat4 result = mat4::identity();
        
        const float c = std::cos(angle);
        const float s = std::sin(angle);

        result.at(0,0) = c;
        result.at(0,1) = -s;
        result.at(1,0) = s;
        result.at(1,1) = c;

        return result;
    }

    // 右手坐标系，相机看向 -Z。
    inline mat4 look_at(
        const vec3& eye,
        const vec3& center,
        const vec3& up
    ) {
        const vec3 f = normalize(center - eye);
        const vec3 s = normalize(cross(f, up));
        const vec3 u = cross(s, f);

        mat4 result = mat4::identity();

        result.at(0, 0) = s.x;
        result.at(0, 1) = s.y;
        result.at(0, 2) = s.z;
        result.at(0, 3) = -dot(s, eye);

        result.at(1, 0) = u.x;
        result.at(1, 1) = u.y;
        result.at(1, 2) = u.z;
        result.at(1, 3) = -dot(u, eye);

        result.at(2, 0) = -f.x;
        result.at(2, 1) = -f.y;
        result.at(2, 2) = -f.z;
        result.at(2, 3) = dot(f, eye);

        return result;
    }

    inline mat4 perspective(
        float fov_y_radians,
        float aspect,
        float near_plane,
        float far_plane
    ) {
        mat4 result;

        const float f = 1.0f / std::tan(fov_y_radians * 0.5f);

        result.at(0, 0) = f / aspect;
        result.at(1, 1) = f;

        result.at(2, 2) =
            (far_plane + near_plane) / (near_plane - far_plane);

        result.at(2, 3) =
            (2.0f * far_plane * near_plane) / (near_plane - far_plane);

        result.at(3, 2) = -1.0f;

        return result;
    }
} // namespace math3d

#endif