#pragma once

#include <GL/glew.h>
#include <cstdio>
#include <utility>

// 独占链接后的程序。所有 GL 调用（包括析构）都需要有效的当前上下文
class gl_program {
    GLuint id_ = 0;

    // 临时着色器在链接完成或任一步失败时自动释放
    struct shader {
        GLuint id;
        explicit shader(GLenum type) : id(glCreateShader(type)) {}
        ~shader(){
            if(id){
                glDeleteShader(id);
            }
        }
        shader(const shader&) = delete;
        shader& operator=(const shader&) = delete;

        bool compile(const char* source) const {
            if (!id || !source){
                return false;
            }
            glShaderSource(id,1,&source,nullptr);
            glCompileShader(id);
            GLint ok = GL_FALSE;
            glGetShaderiv(id,GL_COMPILE_STATUS,&ok);
            if(!ok){
                char log[1024]{};
                glGetShaderInfoLog(id,sizeof(log),nullptr,log);
                std::fprintf(stderr,"Shader compilation failed:\n%s\n",log);
            }
            return ok == GL_TRUE;
        }
    };

public:
    gl_program() = default;
    ~gl_program(){
        if(id_){
            glDeleteProgram(id_);
        }
    }
    gl_program(const gl_program&) = delete;
    gl_program& operator=(const gl_program&) = delete;
    gl_program(gl_program&& other) noexcept : id_(std::exchange(other.id_,0)) {}
    gl_program& operator=(gl_program&& other) noexcept {
        if(this != &other){
            if(id_){
                glDeleteProgram(id_);
            }
            id_ = std::exchange(other.id_,0);
        }
        return *this;
    }
    GLuint id() const noexcept {
        return id_;
    }

    // 仅在两个阶段都编译成功且链接通过后替换原程序
    bool build(const char* vertex_source,const char* fragment_source) {
        shader vertex(GL_VERTEX_SHADER),fragment(GL_FRAGMENT_SHADER);
        if(!vertex.compile(vertex_source) || !fragment.compile(fragment_source)){
            return false;
        }
        gl_program next;
        next.id_ = glCreateProgram();
        if (!next.id_) return false;
        glAttachShader(next.id_,vertex.id);
        glAttachShader(next.id_,fragment.id);
        glLinkProgram(next.id_);
        glDetachShader(next.id_,vertex.id);
        glDetachShader(next.id_,fragment.id);
        GLint ok = GL_FALSE;
        glGetProgramiv(next.id_,GL_LINK_STATUS,&ok);
        if(!ok){
            char log[1024]{};
            glGetProgramInfoLog(next.id_,sizeof(log),nullptr,log);
            std::fprintf(stderr,"Shader linking failed:\n%s\n",log);
            return false;
        }
        *this = std::move(next);
        return true;
    }
};
