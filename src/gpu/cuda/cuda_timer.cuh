#ifndef CUDA_TIMER_CUH
#define CUDA_TIMER_CUH

#include <cuda_runtime.h>

class cuda_timer{
    public:
        cuda_timer(){
            init_error_ = cudaEventCreate(&start_);
            if(init_error_ == cudaSuccess){
                init_error_ = cudaEventCreate(&stop_);
            }
        }

        ~cuda_timer(){
            if(start_ != nullptr){
                cudaEventDestroy(start_);
            }

            if(stop_ != nullptr){
                cudaEventDestroy(stop_);
            }
        }

        cuda_timer(const cuda_timer&) = delete;
        cuda_timer& operator=(const cuda_timer&) = delete;
        
        cudaError_t start(cudaStream_t stream = 0){
            if(init_error_ != cudaSuccess){
                return init_error_;
            }
            return cudaEventRecord(start_,stream);
        }

        cudaError_t stop(cudaStream_t stream = 0){
            if(init_error_ != cudaSuccess){
                return init_error_;
            }
            return cudaEventRecord(stop_,stream);
        }
        
        cudaError_t elapsed_ms(float& milliseconds) const {
            cudaError_t result = cudaEventSynchronize(stop_);
            if(result != cudaSuccess){
                return result;
            }

            return cudaEventElapsedTime(&milliseconds,start_,stop_);
        }
    private:
        cudaEvent_t start_ = nullptr;
        cudaEvent_t stop_ = nullptr;
        cudaError_t init_error_ = cudaSuccess;
};

#endif