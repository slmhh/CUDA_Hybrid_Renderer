#ifndef GL_MESH_HPP
#define GL_MESH_HPP

#include <GL/glew.h>
#include <cstddef>

// OpenGL 光栅化顶点格式
struct gl_vertex {
    float x, y, z;      // 顶点位置
    float u, v;         // 纹理坐标

    // 顶点法线，用于光照计算
    float nx = 0.0f;
    float ny = 0.0f;
    float nz = 0.0f;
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

            // location = 2：顶点法线
            glVertexAttribPointer(
                2,                      // 着色器属性编号
                3,                      // nx、ny、nz
                GL_FLOAT,
                GL_FALSE,
                sizeof(gl_vertex),      // 每个顶点的字节数
                reinterpret_cast<void*>(
                    offsetof(gl_vertex, nx)
                )
            );
            glEnableVertexAttribArray(2);

            glBindVertexArray(0);
            glBindBuffer(GL_ARRAY_BUFFER,0);
        }

        gl_mesh(const gl_mesh&) = delete;
        gl_mesh& operator=(const gl_mesh&) = delete;

        size_t triangle_count() const {
            return static_cast<size_t>(index_count_) / 3;
        }

        size_t index_count() const {
            return static_cast<size_t>(index_count_);
        }

        void draw() const {
            draw_range(0, index_count());
        }

        // first 和 count 按索引计数
        void draw_range(size_t first, size_t count) const {
            if (first > index_count() || count > index_count() - first) return;
            glBindVertexArray(vao_);
            glDrawElements(
                GL_TRIANGLES,
                static_cast<GLsizei>(count),
                GL_UNSIGNED_INT,
                reinterpret_cast<const void*>(first * sizeof(unsigned int))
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