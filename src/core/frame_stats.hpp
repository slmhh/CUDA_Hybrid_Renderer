#ifndef CORE_FRAME_STATS_HPP
#define CORE_FRAME_STATS_HPP

class frame_stats{
    public:
        explicit frame_stats(double current_time)
            : start_time_(current_time){}

        bool update(double current_time){
            frame_count_++;

            const double elapsed = current_time - start_time_;

            // 每0.5s更新一次
            if(elapsed < update_interval){
                return false;
            }

            fps_ = static_cast<double>(frame_count_) / elapsed;
            frame_time_ms_ = elapsed * 1000.0 / frame_count_;

            frame_count_ = 0;
            start_time_ = current_time;

            return true;
        }

        void reset(double current_time){
            start_time_ = current_time;
            frame_count_ = 0;
            fps_ = 0.0;
            frame_time_ms_ = 0.0;
        }

        double fps() const {
            return fps_;
        }

        double frame_time_ms() const {
            return frame_time_ms_;
        }
    private:
        // 单位是秒
        static constexpr double update_interval = 0.5;

        double start_time_ = 0.0;       // 统计周期起始时间
        unsigned int frame_count_ = 0;  // 当前周期累计帧数

        double fps_ = 0.0;              // 评价FPS 
        double frame_time_ms_ = 0.0;    // 平均帧耗时

};

#endif