#ifndef GL_HDR_FRAMEBUFFER_HPP
#define GL_HDR_FRAMEBUFFER_HPP

#include <GL/glew.h>
#include <cstdio>

// 管理 HDR 离屏渲染所需的 OpenGL 资源
class gl_hdr_framebuffer{
    public:
        gl_hdr_framebuffer(){
            glGenFramebuffers(1,&fbo_);
            glGenTextures(1,&color_texture_);
            glGenRenderbuffers(1,&depth_rbo_);
        }

        gl_hdr_framebuffer(const gl_hdr_framebuffer&) = delete;
        gl_hdr_framebuffer& operator=(const gl_hdr_framebuffer&) = delete;

        bool resize(int width,int height){
            if(width <= 0 || height <= 0){
                return false;
            }

            if(width == width_ && height == height_){
                return true;
            }

            glBindFramebuffer(GL_FRAMEBUFFER,fbo_);
            // ================= 颜色附件 =================
            glBindTexture(GL_TEXTURE_2D,color_texture_);

            // 分配浮点颜色纹理
            glTexImage2D(
                GL_TEXTURE_2D,
                0,
                GL_RGBA16F,
                width,
                height,
                0,
                GL_RGBA,
                GL_FLOAT,
                nullptr
            );

            // 后处理时使用线性过滤
            glTexParameteri(
                GL_TEXTURE_2D,
                GL_TEXTURE_MIN_FILTER,
                GL_LINEAR
            );

            glTexParameteri(
                GL_TEXTURE_2D,
                GL_TEXTURE_MAG_FILTER,
                GL_LINEAR
            );

            // 防止纹理边界发生重复采样
            glTexParameteri(
                GL_TEXTURE_2D,
                GL_TEXTURE_WRAP_S,
                GL_CLAMP_TO_EDGE
            );

            glTexParameteri(
                GL_TEXTURE_2D,
                GL_TEXTURE_WRAP_T,
                GL_CLAMP_TO_EDGE
            );

            // 将浮点纹理挂载到 FBO 的颜色附件 0
            glFramebufferTexture2D(
                GL_FRAMEBUFFER,
                GL_COLOR_ATTACHMENT0,
                GL_TEXTURE_2D,
                color_texture_,
                0
            );

            // ================= 深度附件 =================
            glBindRenderbuffer(
                GL_RENDERBUFFER,
                depth_rbo_
            );

            // 分配 24 位深度缓冲
            glRenderbufferStorage(
                GL_RENDERBUFFER,
                GL_DEPTH_COMPONENT24,
                width,
                height
            );

            // 将深度缓冲挂载到 FBO
            glFramebufferRenderbuffer(
                GL_FRAMEBUFFER,
                GL_DEPTH_ATTACHMENT,
                GL_RENDERBUFFER,
                depth_rbo_
            );

            // 检查帧缓冲是否完整
            const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);

            // 恢复默认绑定
            glBindTexture(GL_TEXTURE_2D, 0);
            glBindRenderbuffer(GL_RENDERBUFFER, 0);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);

            if (status != GL_FRAMEBUFFER_COMPLETE) {
                std::fprintf(
                    stderr,
                    "HDR framebuffer incomplete: 0x%x\n",
                    status
                );

                width_ = 0;
                height_ = 0;
                return false;
            }

            // 保存当前有效尺寸
            width_ = width;
            height_ = height;

            std::printf(
                "HDR framebuffer: %d x %d\n",
                width_,
                height_
            );

            return true;
        }

        void bind() const {
            glBindFramebuffer(GL_FRAMEBUFFER,fbo_);

            glViewport(
                0,
                0,
                width_,
                height_
            );
        }

        static void unbind(){
            glBindFramebuffer(GL_FRAMEBUFFER,0);
        }

        GLuint color_texture() const {
            return color_texture_;
        }

        ~gl_hdr_framebuffer(){
            glDeleteRenderbuffers(1,&depth_rbo_);
            glDeleteTextures(1,&color_texture_);
            glDeleteFramebuffers(1,&fbo_);
        }

    private:
        GLuint fbo_ = 0;            // 帧缓冲对象
        GLuint color_texture_ = 0;  // HDR 浮点颜色纹理
        GLuint depth_rbo_ = 0;      // 深度缓冲

        int width_ = 0;
        int height_ = 0;
};
#endif