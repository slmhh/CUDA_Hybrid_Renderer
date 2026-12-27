#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include "../../src/platform/gl_window.hpp"
#include "../../src/rendering/rasterizer/gl_program.hpp"
#include "../../src/rendering/rasterizer/gl_vertex_array.hpp"
#include "../../src/rendering/rasterizer/gl_texture_2d.hpp"
#include "../../src/rendering/rasterizer/raster_renderer.hpp"
#include "../../src/scene/scene.hpp"
#include "../../src/rendering/display/post_process_pass.hpp"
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
            const std::string vertex = "assets/shaders/fullscreen.vert";
            const std::string fragment = "assets/shaders/post_process.frag";
            GLint exposure = -1;
            CHECK(original.load(vertex, fragment, {{"u_exposure_ev", exposure}}));
            CHECK(exposure >= 0);
            program = original.id();
            gl_program moved(std::move(original));
            CHECK(!original.id() && moved.id() == program && glIsProgram(program));
            // 文件缺失或必要 uniform 不存在时，旧程序和已有位置缓存仍然有效。
            if (pass == 0) {
                const GLint saved = exposure;
                CHECK(!moved.load(vertex, "assets/shaders/__missing__.frag"));
                CHECK(!moved.load(vertex, fragment, {{"u_missing", exposure}}));
                CHECK(exposure == saved);
            }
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

            // 同一张图片挂到两个材质的三个通道，实际只需 sRGB 和 R8 两种纹理。
            auto shared = std::make_shared<image_data>(image);
            obj_material mat;
            mat.base_image = mat.roughness_image = mat.metallic_image = shared;
            raster_renderer raster;
            CHECK(raster.initialize("assets/shaders",{mat,mat}));
            CHECK(raster.texture_count() == 2);
            CHECK(raster.upload_mesh(1,{{0,0,0,0,0},{1,0,0,1,0},{0,1,0,0,1}},
                                     {0,1,2,0,1,2},{0,1}));
            scene world;
            CHECK(world.add_mesh("Shared",1));
            scene_frame frame{};
            CHECK(world.prepare_frame(64,48,frame));
            raster_stats stats;
            CHECK(raster.draw({frame,0},world.objects(),stats) && stats.draw_calls == 2);
            GLint ids[3]{};
            for(int unit = 0; unit < 3; ++unit){
                glActiveTexture(GL_TEXTURE0 + unit);
                glGetIntegerv(GL_TEXTURE_BINDING_2D,&ids[unit]);
                GLint format = 0;
                glGetTexLevelParameteriv(GL_TEXTURE_2D,0,GL_TEXTURE_INTERNAL_FORMAT,&format);
                CHECK(format == (unit == 0 ? GL_SRGB8_ALPHA8 : GL_R8));
            }
            CHECK(ids[0] && ids[1] && ids[0] != ids[1] && ids[1] == ids[2]);
            glActiveTexture(GL_TEXTURE0);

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
