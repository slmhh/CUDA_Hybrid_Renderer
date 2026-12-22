#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

// 独占连续显存。按元素计数，只支持可按字节复制的类型
template<class T>
class device_buffer {
    static_assert(std::is_trivially_copyable_v<T>,"GPU elements must be trivially copyable");
    struct deleter {
        void operator()(T* p) const noexcept { 
            cudaFree(p);
        }
    };
    std::unique_ptr<T,deleter> storage_;
    std::size_t size_ = 0;      // 当前有效元素数
    std::size_t capacity_ = 0;  // 已分配容量，缩小时保留

public:
    device_buffer() = default;
    device_buffer(const device_buffer&) = delete;
    device_buffer& operator=(const device_buffer&) = delete;

    // 移动只转移所有权，源对象回到可再次使用的空状态。
    device_buffer(device_buffer&& other) noexcept {
        *this = std::move(other);
    }

    device_buffer& operator=(device_buffer&& other) noexcept {
        if(this != &other){
            storage_ = std::move(other.storage_);
            size_ = std::exchange(other.size_,0);
            capacity_ = std::exchange(other.capacity_,0);
        }
        return *this;
    }

    T* data() noexcept {
        return storage_.get();
    }
    const T* data() const noexcept {
        return storage_.get();
    }
    std::size_t size() const noexcept {
        return size_;
    }
    std::size_t capacity() const noexcept {
        return capacity_;
    }

    void reset() noexcept {
        storage_.reset();
        size_ = capacity_ = 0;
    }

    // 扩容后由调用者覆盖写入，不复制旧内容。分配失败时保留原缓冲区
    bool resize(std::size_t count,std::string& error){
        if(count > std::numeric_limits<std::size_t>::max() / sizeof(T)){
            error = "Device buffer size overflow.";
            return false;
        }

        if(count > capacity_){
            T* next = nullptr;
            const auto code = cudaMalloc(&next,count * sizeof(T));
            if(code != cudaSuccess){
                error = std::string("cudaMalloc: ") + cudaGetErrorString(code);
                return false;
            }
            storage_.reset(next);
            capacity_ = count;
        }
        size_ = count;
        error.clear();
        return true;
    }

    // 容量足够时原地覆盖。需要失败回滚时，由上层先上传到临时对象
    bool upload(const T* host,std::size_t count,std::string& error){
        if(count && !host){
            error = "Missing host upload data.";
            return false;
        }
        if(!resize(count,error)) return false;
        if(!count) return true;
        const auto code = cudaMemcpy(data(),host,count * sizeof(T),cudaMemcpyHostToDevice);
        if(code != cudaSuccess){
            error = std::string("Upload: ") + cudaGetErrorString(code);
            return false;
        }
        return true;
    }

    // 仅下载有效元素，host_capacity 是目标可容纳的元素数
    bool download(T* host,std::size_t host_capacity,std::string& error) const {
        if(size_ > host_capacity || (size_ && !host)){
            error = "Invalid download destination.";
            return false;
        }
        if(size_){
            const auto code = cudaMemcpy(host,data(),size_ * sizeof(T),cudaMemcpyDeviceToHost);
            if(code != cudaSuccess){
                error = std::string("Download: ") + cudaGetErrorString(code);
                return false;
            }
        }
        error.clear();
        return true;
    }
};
