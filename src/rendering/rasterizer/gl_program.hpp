#pragma once

#include <GL/glew.h>
#include <cstdio>
#include <utility>
#include <fstream>
#include <sstream>
#include <initializer_list>
#include <string>
#include <vector>

// 独占链接后的程序。所有 GL 调用（包括析构）都需要有效的当前上下文
class gl_program {
    GLuint id_ = 0;

    // 临时着色器在链接完成或任一步失败时自动释放
    struct shader {
        GLuint id;
        explicit shader(GLenum type) : id(glCreateShader(type)){}
        ~shader(){
            if(id){
                glDeleteShader(id);
            }
        }
        shader(const shader&) = delete;
        shader& operator=(const shader&) = delete;

        bool compile(const char* source) const {
            if(!id || !source){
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
    gl_program(gl_program&& other) noexcept : id_(std::exchange(other.id_,0)){}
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
    bool build(const char* vertex_source,const char* fragment_source){
        shader vertex(GL_VERTEX_SHADER),fragment(GL_FRAGMENT_SHADER);
        if(!vertex.compile(vertex_source) || !fragment.compile(fragment_source)){
            return false;
        }
        gl_program next;
        next.id_ = glCreateProgram();
        if(!next.id_) return false;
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

    struct required_uniform {
        const char* name;
        GLint& location; // 借用调用方的缓存，仅在整个程序验证成功后写入
    };

    // 读取、编译并检查必需的 uniform
    bool load(const std::string& vertex_path,
            const std::string& fragment_path,
            std::initializer_list<required_uniform> required = {}){
        auto read = [](const std::string& path, std::string& source){
            std::ifstream file(path, std::ios::binary);
            std::ostringstream text;
            if(!file || !(text << file.rdbuf())){
                std::fprintf(stderr, "Cannot read GLSL file: %s\n", path.c_str());
                return false;
            }
            source = text.str();
            return true;
        };
        std::string vertex, fragment;
        if(!read(vertex_path, vertex) || !read(fragment_path, fragment)){
            return false;
        }
        gl_program next;
        if(!next.build(vertex.c_str(), fragment.c_str())){
            std::fprintf(stderr, "GLSL program failed: %s + %s\n",
                         vertex_path.c_str(), fragment_path.c_str());
            return false;
        }
        std::vector<GLint> locations;
        for(const auto& item : required){
            const GLint location = glGetUniformLocation(next.id(), item.name);
            if(location < 0){
                std::fprintf(stderr, "Missing uniform %s in %s + %s\n",
                             item.name, vertex_path.c_str(), fragment_path.c_str());
                return false;
            }
            locations.push_back(location);
        }
        *this = std::move(next);
        std::size_t i = 0;
        for(const auto& item : required){
            item.location = locations[i++];
        }
        return true;
    }
};
