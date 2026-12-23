#pragma once

#include <GL/glew.h>
#include "../../loading/image_data.hpp"
#include <utility>

enum class gl_texture_type {
    BASE_COLOR,
    ROUGHNESS,
    METALLIC
};

// 独占一张材质纹理，容器扩容时只转移 GL 名称，不复制像素
class gl_texture_2d {
    GLuint id_ = 0;
public:
    gl_texture_2d() = default;
    ~gl_texture_2d(){
        if(id_){
            glDeleteTextures(1, &id_);
        }
    }
    gl_texture_2d(const gl_texture_2d&) = delete;
    gl_texture_2d& operator=(const gl_texture_2d&) = delete;
    gl_texture_2d(gl_texture_2d&& other) noexcept : id_(std::exchange(other.id_, 0)) {}
    gl_texture_2d& operator=(gl_texture_2d&& other) noexcept {
        if(this != &other){
            if(id_){
                glDeleteTextures(1, &id_);
            }
            id_ = std::exchange(other.id_, 0);
        }
        return *this;
    }
    GLuint id() const noexcept {
        return id_;
    }

    // 与 CUDA 共享顶行优先的 RGBA8
    bool upload(const image_data& image, gl_texture_type type) {
        if(!image.valid()){
            return false;
        }
        gl_texture_2d next;
        glGenTextures(1, &next.id_);
        if(!next.id_){
            return false;
        }
        GLint previous = 0;
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &previous);
        glBindTexture(GL_TEXTURE_2D, next.id_);
        const GLint format = type == gl_texture_type::BASE_COLOR ? GL_SRGB8_ALPHA8 : GL_R8;
        glTexImage2D(GL_TEXTURE_2D, 0, format, image.width, image.height, 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, image.pixels.data());
        glGenerateMipmap(GL_TEXTURE_2D);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(previous));
        if(glGetError() != GL_NO_ERROR){
            return false;
        }
        *this = std::move(next);
        return true;
    }
};
