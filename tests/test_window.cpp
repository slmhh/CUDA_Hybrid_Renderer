#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include "../src/platform/gl_window.hpp"
#include "../src/rendering/rasterizer/gl_program.hpp"
#include "../src/rendering/rasterizer/gl_vertex_array.hpp"
#include "../src/rendering/rasterizer/gl_texture_2d.hpp"
#include "../src/rendering/rasterizer/gl_post_process.hpp"
#include <cstdio>
#include <type_traits>
#include <utility>

static_assert(!std::is_copy_constructible_v<gl_window>);
static_assert(!std::is_copy_constructible_v<gl_program>);
static_assert(!std::is_copy_constructible_v<gl_texture_2d>);

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "Line %d failed: %s\n", __LINE__, #expr); return 1; \
} } while (false)

int main() {
    std::string error;
    for (int pass = 0; pass < 4; ++pass) {
        gl_window window;
        CHECK(!window.open(0, 48, "invalid", error, false));
        CHECK(window.open(64, 48, "R11", error, false));
        CHECK(!window.open(64, 48, "duplicate", error, false));
        CHECK(glfwGetCurrentContext() == window.get());
        GLuint program = 0, texture = 0, vao = 0;
        {
            gl_program original;
            CHECK(original.build(post_vertex_shader_source, post_fragment_shader_source));
            program = original.id();
            gl_program moved(std::move(original));
            CHECK(!original.id() && moved.id() == program && glIsProgram(program));
            // 模拟编译失败，已有程序仍然有效。
            CHECK(!moved.build(nullptr, post_fragment_shader_source));
            CHECK(moved.id() == program);

            image_data image;
            image.width = image.height = 1;
            image.pixels = {64, 128, 192, 255};
            gl_texture_2d first, second;
            CHECK(first.upload(image, gl_texture_type::BASE_COLOR));
            CHECK(second.upload(image, gl_texture_type::ROUGHNESS));
            texture = first.id();
            const GLuint replaced = second.id();
            second = std::move(first);
            CHECK(!first.id() && !glIsTexture(replaced) && glIsTexture(texture));
            CHECK(!second.upload({}, gl_texture_type::METALLIC) && second.id() == texture);

            gl_vertex_array array;
            vao = array.id();
            glBindVertexArray(vao);
            CHECK(glIsVertexArray(vao));
            glBindVertexArray(0);
        }
        // 句柄已经释放，上下文仍然有效，检查顺序与实际 GL 状态。
        CHECK(glfwGetCurrentContext() == window.get());
        CHECK(!glIsProgram(program) && !glIsTexture(texture) && !glIsVertexArray(vao));
        CHECK(glGetError() == GL_NO_ERROR);
    }
    std::puts("[PASS] 4 window cycles, GL ownership and destruction order");
    return 0;
}
