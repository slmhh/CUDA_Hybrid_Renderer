#ifndef CORE_ORBIT_CAMERA_HPP
#define CORE_ORBIT_CAMERA_HPP

#include"math3d.hpp"

#include<algorithm>
#include<cmath>

class orbit_camera{
    public:
        orbit_camera(
            const math3d::vec3& eye,
            const math3d::vec3& target
        ) : target_(target){
            const math3d::vec3 offset = eye - target;

            // 相机与目标之间的距离
            distance_ = std::clamp(
                math3d::length(offset),
                min_distance_,
                max_distance_
            );

            // 在 XZ 平面上的投影长度
            const float horizontal = std::sqrt(
                offset.x * offset.x + offset.z * offset.z
            );

            yaw_ = std::atan2(offset.x,offset.z);

            pitch_ = std::clamp(
                std::atan2(offset.y,horizontal),
                -pitch_limit_,
                pitch_limit_
            );
        }
        // 根据球坐标计算相机的世界空间位置
        math3d::vec3 position() const {
            const float cos_pitch = std::cos(pitch_);

            const math3d::vec3 offset(
                distance_ * cos_pitch * std::sin(yaw_),
                distance_ * std::sin(pitch_),
                distance_ * cos_pitch * std::cos(yaw_)
            );

            return target_ + offset;
        }
        math3d::vec3 target() const {
            return target_;
        }
        math3d::vec3 world_up() const { return world_up_; }
        // 根据当前相机位置生成视图矩阵
        math3d::mat4 view_matrix() const {
            return math3d::look_at(
                position(),
                target_,
                world_up_
            );
        }

        // 鼠标左键拖动，围绕物体旋转
        void rotate(float dx,float dy){
            yaw_ -= dx * rotation_speed_;
            pitch_ += dy * rotation_speed_;

            pitch_ = std::clamp(
                pitch_,
                -pitch_limit_,
                pitch_limit_
            );
        }
        // 鼠标滚轮，改变相机与物体的距离
        void dolly(float scroll_delta){
            distance_ *= std::exp(
                -scroll_delta * zoom_speed_
            );

            distance_ = std::clamp(
                distance_,
                min_distance_,
                max_distance_
            );
        }
        // 鼠标右键拖动，沿相机的水平和竖直方向平移
        void pan(
            float dx,
            float dy,
            float fov_y_radians,
            int window_height
        ){
            if(window_height <= 0){
                return;
            }

            // 前方
            const math3d::vec3 forward = math3d::normalize(target_ - position());
            // 右方
            const math3d::vec3 right   = math3d::normalize(
                math3d::cross(forward,world_up_)
            );
            // 上方
            const math3d::vec3 up = math3d::cross(right,forward);
            const float visible_height = 2.0f * distance_ * std::tan(fov_y_radians * 0.5f);
            const float world_per_pixel = visible_height / static_cast<float>(window_height);
            target_ = target_ - right * (dx * world_per_pixel) + up * (dy * world_per_pixel);
        }
    private:
        // 相机观察目标点
        math3d::vec3 target_;

        // 世界坐标系的向上方向
        math3d::vec3 world_up_{0.0f,1.0f,0.0f};
        float yaw_ = 0.0f;      // 水平旋转角
        float pitch_ = 0.0f;     // 俯仰角
        float distance_ = 5.0f; // 相机距离

        // 鼠标每移动一个单位旋转角度
        static constexpr float rotation_speed_ = 0.005f;

        // 滚轮灵敏度
        static constexpr float zoom_speed_ = 0.12f;

        // 相机的距离范围限制
        static constexpr float min_distance_ = 0.3f;
        static constexpr float max_distance_ = 50.0f;

        // 最大俯仰角
        float pitch_limit_ = math3d::radians(89.0f);
};

#endif
