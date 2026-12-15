#ifndef GL_MESH_HPP
#define GL_MESH_HPP

#include <GL/glew.h>
#include <cstddef>

struct gl_vertex{
    float x,y,z;
    float u,v; 
};

class gl_mesh{
    public:
        gl_mesh(
            const gl_vertex* vertices,
            size_t vertex_count,
            const unsigned int* indices,
            size_t index_count
        ) : index_count_(static_cast<GLsizei>(index_count)){
            // 创建 GPU 资源
            glGenVertexArrays(1,&vao_);
            glGenBuffers(1,&vbo_);
            glGenBuffers(1,&ebo_);

            // 开始配置 VAO
            glBindVertexArray(vao_);
            // 上传顶点数据
            glBindBuffer(GL_ARRAY_BUFFER,vbo_);
            glBufferData(
                GL_ARRAY_BUFFER,
                static_cast<GLsizeiptr>(
                    vertex_count * sizeof(gl_vertex)
                ),
                vertices,
                GL_STATIC_DRAW
            );
            // 上传索引数据
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER,ebo_);
            glBufferData(
                GL_ELEMENT_ARRAY_BUFFER,
                static_cast<GLsizeiptr>(
                    index_count * sizeof(unsigned int)
                ),
                indices,
                GL_STATIC_DRAW
            );
            // 顶点位置 xyz
            glVertexAttribPointer(
                0,
                3,
                GL_FLOAT,
                GL_FALSE,
                sizeof(gl_vertex),
                reinterpret_cast<void*>(
                    offsetof(gl_vertex,x)
                )
            );
            glEnableVertexAttribArray(0);

            // 纹理坐标 uv
            glVertexAttribPointer(
                1,
                2,
                GL_FLOAT,
                GL_FALSE,
                sizeof(gl_vertex),
                reinterpret_cast<void*>(
                    offsetof(gl_vertex,u)
                )
            );
            glEnableVertexAttribArray(1);

            glBindVertexArray(0);
            glBindBuffer(GL_ARRAY_BUFFER,0);
        }

        gl_mesh(const gl_mesh&) = delete;
        gl_mesh operator=(const gl_mesh&) = delete;

        void draw() const{
            glBindVertexArray(vao_);
            glDrawElements(
                GL_TRIANGLES,
                index_count_,
                GL_UNSIGNED_INT,
                nullptr
            );
            glBindVertexArray(0);
        }

        ~gl_mesh(){
            glDeleteVertexArrays(1,&vao_);
            glDeleteBuffers(1,&vbo_);
            glDeleteBuffers(1,&ebo_);
        }
    private:
        GLuint vao_ = 0; // 顶点数组对象
        GLuint vbo_ = 0; // 顶点缓冲对象
        GLuint ebo_ = 0; // 索引缓冲对象

        GLsizei index_count_ = 0; // 绘制所需的索引数量
};

#endif