#ifndef RENDER_BENCHMARK_CUH
#define RENDER_BENCHMARK_CUH

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstddef>

struct path_trace_settings{
    int spp = 8;
    int max_depth = 6;
    float resolution_scale = 0.5f;
};

struct path_trace_profile{
    float kernel_ms = 0.0f;     // GPU 路径追踪耗时
    double render_cpu_ms = 0.0;  // CPU 侧调用渲染函数并等待执行完成的时间
    double download_ms = 0.0;   // CUDA 显存到 CPU 内存下载耗时
    double upload_ms = 0.0;     // CPU 内存到 OpenGL 纹理上传耗时
    double total_ms = 0.0;      // 端到端显示耗时
    size_t image_bytes = 0;     // 单张 HDR 图像大小，单位字节
};


struct benchmark_result{
    int width = 0;
    int height = 0;

    path_trace_settings settings{};

    // 各阶段耗时的中位数
    float kernel_ms = 0.0f;   
    double render_cpu_ms = 0.0;
    double download_ms = 0.0; 
    double upload_ms = 0.0;   
    double total_ms = 0.0;    

    size_t image_bytes = 0;   
};

class render_benchmark{
    public:
        static constexpr int warmup_count = 3;
        static constexpr int measure_count = 7;
        static constexpr int case_count = 4;

        // 测试阶段状态机
        enum class phase{
            idle,       // 空闲
            warmup,     // 预热
            measure,    // 正式测量
            finished    // 测试完成
        };

        void start(
            const path_trace_settings& settings,
            bool vsync,
            int width,
            int height
        ){
            saved_settings_ = settings;
            saved_vsync_ = vsync;

            window_width_ = width;
            window_height_ = height;

            case_index_ = 0;
            iteration_ = 0;

            samples_ = {};
            result_ = {};

            phase_ = phase::warmup;

            std::printf(
                "\n========== Benchmark Started ==========\n"
                "Test cases : %d\n"
                "Warmup     : %d\n"
                "Measurements: %d\n\n",
                case_count,
                warmup_count,
                measure_count
            );
        }

        bool running() const {
            return phase_ == phase::warmup || phase_ == phase::measure;
        }

        bool finished() const {
            return phase_ == phase::finished;
        }

        const path_trace_settings& settings() const {
            return configurations_[case_index_];
        }

        const path_trace_settings& saved_settings() const {
            return saved_settings_;
        }

        bool saved_vsync() const{
            return saved_vsync_;
        }

        bool window_changed(int width,int height) const {
            return width != window_width_ || height != window_height_;
        }

        void reset(){
            phase_ = phase::idle;
            case_index_ = 0;
            iteration_ = 0;
        }

        void submit(
            const path_trace_profile& profile,
            int width,
            int height
        ){
            // ================= 预热阶段 =================
            if(phase_ == phase::warmup){
                iteration_++;
                // 预热结束，进入正式测量
                if(iteration_ >= warmup_count){
                    phase_ = phase::measure;
                    iteration_ = 0;
                }
                return;
            }
            // ================= 正式测量 ================= 
            if(phase_ != phase::measure){
                return;
            }          
            samples_[iteration_] = profile;
            iteration_++;

            if(iteration_ < measure_count){
                return;
            }

            finish_case(width,height);
            if(case_index_ + 1 >= case_count){
                phase_ = phase::finished;
                return;
            }
            case_index_++;
            iteration_ = 0;
            phase_ = phase::warmup;
        }

        void print_report() const {
            std::printf(
                "\n"
                "====================== CUDA Benchmark ======================\n"
                "All times are medians in milliseconds.\n\n"
            );

            std::printf(
                "%-12s %5s %9s %9s %9s %9s %9s %9s\n",
                "Resolution",
                "SPP",
                "Kernel",
                "Host Call",
                "D2H",
                "Upload",
                "Total",
                "Hz"
            );

            for(const benchmark_result& result : result_){
                char resolution[32];

                std::snprintf(
                    resolution,
                    sizeof(resolution),
                    "%dx%d",
                    result.width,
                    result.height
                );
                const double hz = result.total_ms > 0.0 ? 1000.0 / result.total_ms : 0.0;
                
                std::printf(
                    "%-12s %5d %9.3f %9.3f "
                    "%9.3f %9.3f %9.3f %9.2f\n",

                    resolution,
                    result.settings.spp,
                    result.kernel_ms,
                    result.render_cpu_ms,
                    result.download_ms,
                    result.upload_ms,
                    result.total_ms,
                    hz
                );
            }
            std::printf(
                "\n"
                "==================== Benchmark Finished ====================\n\n"
            );
        }
    private:
        const std::array<path_trace_settings,case_count> configurations_ = {{
            {1, 6, 0.5f},
            {8, 6, 0.5f},

            {1, 6, 1.0f},
            {8, 6, 1.0f}
        }};

        phase phase_ = phase::idle;     // 当前阶段
        int case_index_ = 0;            // 当前测试编号
        int iteration_ = 0;             // 已完成测试次数
        std::array<path_trace_profile,measure_count> samples_{}; // 保存数据
        std::array<benchmark_result,case_count> result_{};       // 保存每组结果
        path_trace_settings saved_settings_{};                   // 保存渲染配置

        bool saved_vsync_ = true;       // 保存垂直同步状态

        int window_width_ = 0;          // 窗口尺寸
        int window_height_ = 0;

        template<typename Getter>
        double median(Getter getter) const {
            std::array<double,measure_count> values{};
            
            for(int i = 0;i < measure_count;i++){
                values[i] = getter(samples_[i]);
            }

            std::sort(values.begin(),values.end());

            if constexpr (measure_count % 2 == 1){
                return values[measure_count / 2];
            }
            else{
                return (values[measure_count / 2] + values[measure_count / 2 - 1]) * 0.5;
            }
        }

        void finish_case(int width,int height){
            benchmark_result& result = result_[case_index_];

            result.width = width;
            result.height = height;

            result.settings = configurations_[case_index_];

            result.kernel_ms = median(
                [](const path_trace_profile& p){
                    return p.kernel_ms;
                }
            );

            result.render_cpu_ms = median(
                [](const path_trace_profile& p){
                    return p.render_cpu_ms;
                }
            );

            result.download_ms = median(
                [](const path_trace_profile& p){
                    return p.download_ms;
                }
            );

            result.upload_ms = median(
                [](const path_trace_profile& p){
                    return p.upload_ms;
                }
            );

            result.total_ms = median(
                [](const path_trace_profile& p){
                    return p.total_ms;
                }
            );

            result.image_bytes = samples_[0].image_bytes;

            std::printf(
                "Case %d/%d completed: "
                "%dx%d, %d spp, %.3f ms\n",
                case_index_ + 1,
                case_count,
                width,
                height,
                result.settings.spp,
                result.total_ms
            );
        }
};
#endif