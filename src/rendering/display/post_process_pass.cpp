#include "post_process_pass.hpp"

bool post_process_pass::initialize(const std::string& shader_dir) {
    return fullscreen_.id() && program_.load(
        shader_dir + "/fullscreen.vert", shader_dir + "/post_process.frag",
        {{"u_hdr_texture", sampler_}, {"u_exposure_ev", exposure_},
         {"u_tone_mapping", tone_}, {"u_flip_y", flip_}, {"u_debug_mode", debug_}});
}

void post_process_pass::draw(GLuint hdr, display_viewport viewport,
                             const display_settings& settings) const {
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(viewport.x, viewport.y, viewport.width, viewport.height);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    // 片段着色器手动做 sRGB 编码，避免硬件再次转换。
    glDisable(GL_FRAMEBUFFER_SRGB);
    glUseProgram(program_.id());
    glUniform1i(sampler_, 0);
    glUniform1f(exposure_, settings.exposure_ev);
    glUniform1i(tone_, settings.tone_mapping);
    glUniform1i(flip_, settings.flip_y);
    glUniform1i(debug_, settings.debug_mode);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, hdr);
    glBindVertexArray(fullscreen_.id());
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glBindVertexArray(0);
    glBindTexture(GL_TEXTURE_2D, 0);
    glUseProgram(0);
}
