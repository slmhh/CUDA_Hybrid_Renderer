#pragma once

// 路径追踪质量参数，交互预览与基准测试共用
struct path_trace_settings{
    int spp = 8;
    int max_depth = 6;
    float resolution_scale = 0.5f;
};
