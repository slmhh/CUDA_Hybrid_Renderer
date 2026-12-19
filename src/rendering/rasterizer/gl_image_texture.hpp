#ifndef GL_IMAGE_TEXTURE_HPP
#define GL_IMAGE_TEXTURE_HPP

#include <GL/glew.h>
#include <cstddef>

class gl_image_texture{
    public:
        gl_image_texture(){
            glGenTextures(1,&texture_);
            glBindTexture(GL_TEXTURE_2D,texture_);

            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);

            glBindTexture(GL_TEXTURE_2D,0);
        }

        gl_image_texture(const gl_image_texture&) = delete;
        gl_image_texture& operator=(const gl_image_texture&) = delete;

        bool resize(int width,int height){
            if(width <= 0 || height <= 0){
                return false;
            }

            if(width == width_ && height == height_){
                return true;
            }

            glBindTexture(GL_TEXTURE_2D,texture_);
            
            glTexImage2D(
                GL_TEXTURE_2D,
                0,
                GL_RGB32F,
                width,
                height,
                0,
                GL_RGB,
                GL_FLOAT,
                nullptr
            );

            glBindTexture(GL_TEXTURE_2D,0);

            if(glGetError() != GL_NO_ERROR){
                return false;
            }

            width_ = width;
            height_ = height;

            return true;
        }

        bool upload(const void* pixels,int width,int height){
            if(pixels == nullptr){
                return false;
            }

            if(!resize(width,height)){
                return false;
            }

            glBindTexture(GL_TEXTURE_2D,texture_);

            GLint previous_alignment = 0;
            glGetIntegerv(GL_UNPACK_ALIGNMENT,&previous_alignment);
            glPixelStorei(GL_UNPACK_ALIGNMENT,1);

            glTexSubImage2D(
                GL_TEXTURE_2D,
                0,
                0,
                0,
                width_,
                height_,
                GL_RGB,
                GL_FLOAT,
                pixels
            );
            glPixelStorei(GL_UNPACK_ALIGNMENT,previous_alignment);
            glBindTexture(GL_TEXTURE_2D,0);

            return glGetError() == GL_NO_ERROR;
        }

        GLuint id() const {
            return texture_;
        }

        int width() const {
            return width_;
        }

        int height() const {
            return height_;
        }

        void bind(unsigned int unit = 0) const {
            glActiveTexture(GL_TEXTURE0 + unit);

            glBindTexture(GL_TEXTURE_2D,texture_);
        }

        ~gl_image_texture(){
            glDeleteTextures(1,&texture_);
        }
    private:
        GLuint texture_ = 0;    // OpenGL 纹理对象 ID
        int width_ = 0;
        int height_ = 0;
};

#endif