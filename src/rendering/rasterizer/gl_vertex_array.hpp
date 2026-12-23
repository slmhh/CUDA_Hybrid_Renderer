#pragma once

#include <GL/glew.h>

// 全屏三角形通过 gl_VertexID 生成顶点，Core 模式仍要求绑定一个 VAO
class gl_vertex_array {
    GLuint id_ = 0;
public:
    gl_vertex_array(){
        glGenVertexArrays(1, &id_);
    }
    ~gl_vertex_array(){
        if(id_){
            glDeleteVertexArrays(1, &id_);
        }
    }
    gl_vertex_array(const gl_vertex_array&) = delete;
    gl_vertex_array& operator=(const gl_vertex_array&) = delete;
    GLuint id() const noexcept {
        return id_;
    }
};
