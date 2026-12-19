#ifndef DEVICE_FRAMEBUFFER_CUH
#define DEVICE_FRAMEBUFFER_CUH

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <memory>
#include <string>
#include <vector>

class device_framebuffer{
    public:
        device_framebuffer() = default;
        device_framebuffer(const device_framebuffer&) = delete;
        device_framebuffer& operator=(const device_framebuffer&) = delete;

        bool resize(int width,int height,std::string& error_message){
            if(width <= 0 || height <= 0){
                error_message = "Invalid framebuffer dimesions.";
                return false;
            }

            if(width == width_ && height == height_ && device_pixels_ != nullptr){
                error_message.clear();
                return true;
            }

            if(static_cast<size_t>(width) > 
               std::numeric_limits<size_t>::max() / sizeof(float3) / static_cast<size_t>(height)){
                error_message = "Framebuffer size overflow.";
                return false;
            }
            
            const size_t bytes = static_cast<size_t>(width) * height * sizeof(float3);

            float3* new_pixels = nullptr;

            const cudaError_t result = cudaMalloc(&new_pixels,bytes);

            if(result != cudaSuccess){
                error_message = std::string("Framebuffer allocation failed: ")
                              + cudaGetErrorString(result);
                return false;
            }

            device_pixels_.reset(new_pixels);

            width_ = width;
            height_ = height;

            error_message.clear();

            return true;
        }

        float3* data(){
            return device_pixels_.get();
        }

        const float3* data() const {
            return device_pixels_.get();
        }

        int width() const {
            return width_;
        }

        int height() const {
            return height_;
        }

        size_t pixel_count() const {
            return static_cast<size_t>(width_) * height_;
        }

        size_t size_bytes() const {
            return pixel_count() * sizeof(float3);
        }

        bool download(
            std::vector<float3>& host_pixels,
            std::string& error_message
        ) const {
            if(device_pixels_ == nullptr){
                error_message = "Framebuffer is not allocated";
                return false;
            }

            host_pixels.resize(pixel_count());

            const cudaError_t result = cudaMemcpy(
                host_pixels.data(),
                device_pixels_.get(),
                size_bytes(),
                cudaMemcpyDeviceToHost
            );

            if(result != cudaSuccess){
                error_message = std::string("Framebuffer download faild: ")
                              + cudaGetErrorString(result);
                return false;
            }

            error_message.clear();

            return true;
        }
    private:
        struct framebuffer_deleter{
            void operator()(float3* pixels) const noexcept{
                if(pixels != nullptr){
                    cudaFree(pixels);
                }
            }
        };

        int width_ = 0;
        int height_ = 0;

        std::unique_ptr<float3,framebuffer_deleter> device_pixels_;
};

#endif