#pragma once

#include "gl_image_texture.hpp"
#include "../../gpu/cuda/device_framebuffer.cuh"
#include "../../profiling/render_profile.hpp"
#include <GLFW/glfw3.h>
#include <vector>

// 通过主机内存中转线性 HDR 图像
class host_image_presenter {
    std::vector<float3> pixels_;
    gl_image_texture image_;
public:
    const gl_image_texture& image() const {
        return image_;
    }

    bool upload(const device_framebuffer& frame,std::string& error,path_trace_profile* profile){
        const double start = profile ? glfwGetTime() : 0.0;
        if(!frame.download(pixels_,error)){
            return false;
        }
        if(profile){
            profile->download_ms = (glfwGetTime() - start) * 1000.0;
            profile->image_bytes = frame.size_bytes();
        }

        glActiveTexture(GL_TEXTURE0);
        const double upload_start = profile ? glfwGetTime() : 0.0;
        if(!image_.upload(pixels_.data(),frame.width(),frame.height())){
            error = "Failed to upload CUDA HDR image.";
            return false;
        }
        if(profile){
            glFinish();
            profile->upload_ms = (glfwGetTime() - upload_start) * 1000.0;
        }
        return true;
    }
};
