#ifndef GL_SHADER_HPP
#define GL_SHADER_HPP

#include <GL/glew.h>
#include <cstdio>


inline GLuint compile_shader(GLenum type, const char* source) {
    const GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);

    GLint success = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);

    if (success == GL_FALSE) {
        char log[512] = {};
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        std::fprintf(stderr, "Shader compilation failed:\n%s\n", log);
        glDeleteShader(shader);
        return 0;
    }

    return shader;
}

// 编译并链接一组顶点着色器和片段着色器
inline GLuint create_shader_program(
    const char* vertex_source,
    const char* fragment_source
) {
    const GLuint vertex_shader =
        compile_shader(GL_VERTEX_SHADER, vertex_source);

    const GLuint fragment_shader =
        compile_shader(GL_FRAGMENT_SHADER, fragment_source);

    if (vertex_shader == 0 || fragment_shader == 0) {
        if (vertex_shader != 0) {
            glDeleteShader(vertex_shader);
        }

        if (fragment_shader != 0) {
            glDeleteShader(fragment_shader);
        }

        return 0;
    }

    const GLuint program = glCreateProgram();

    glAttachShader(program, vertex_shader);
    glAttachShader(program, fragment_shader);

    glLinkProgram(program);

    GLint success = GL_FALSE;

    glGetProgramiv(
        program,
        GL_LINK_STATUS,
        &success
    );

    // 链接完成后，删除独立的着色器对象
    glDeleteShader(vertex_shader);
    glDeleteShader(fragment_shader);

    if (success == GL_FALSE) {
        char log[1024] = {};

        glGetProgramInfoLog(
            program,
            sizeof(log),
            nullptr,
            log
        );

        std::fprintf(
            stderr,
            "Shader linking failed:\n%s\n",
            log
        );

        glDeleteProgram(program);

        return 0;
    }

    return program;
}


#endif