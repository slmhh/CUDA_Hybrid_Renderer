#pragma once

#include "../core/math3d.hpp"

struct transform{
    math3d::vec3 position{
        0.0f,0.0f,0.0f
    };

    math3d::vec3 rotation{
        0.0f,0.0f,0.0f
    };

    math3d::vec3 scale{
        1.0f,1.0f,1.0f
    };

    math3d::mat4 local_matrix() const {
        const math3d::mat4 T = math3d::translate(position);

        const math3d::mat4 Rx = math3d::rotate_x(rotation.x);
        const math3d::mat4 Ry = math3d::rotate_y(rotation.y);
        const math3d::mat4 Rz = math3d::rotate_z(rotation.z);
        const math3d::mat4 R = Rz * Ry * Rx;

        const math3d::mat4 S = math3d::scale(scale);
        return T * R * S;
    }

};