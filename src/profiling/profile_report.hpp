#pragma once

#include "render_profile.hpp"
#include "../rendering/render_settings.hpp"
#include <cstdio>

inline void print_profile(const path_trace_profile& profile,
                          const path_trace_settings& cuda_settings,
                          int width,
                          int height,
                          bool vsync_enabled){
    const double image_mib = static_cast<double>(profile.image_bytes) / (1024.0 * 1024.0);

    // D2H 有效带宽，单位 GB/s
    const double download_bandwidth =
        profile.download_ms > 0.0
        ? profile.image_bytes /
            (profile.download_ms * 1.0e6)
        : 0.0;

    // OpenGL 上传有效带宽，单位 GB/s
    const double upload_bandwidth =
        profile.upload_ms > 0.0
        ? profile.image_bytes /
            (profile.upload_ms * 1.0e6)
        : 0.0;

    // 单次完整更新耗时对应的理论更新率
    const double update_rate =
        profile.total_ms > 0.0
        ? 1000.0 / profile.total_ms
        : 0.0;

    // 数据中转耗时占比
    const double transfer_percentage =
        profile.total_ms > 0.0
        ? (profile.download_ms + profile.upload_ms)
            / profile.total_ms * 100.0
        : 0.0;

    std::printf(
        "\n"
        "========== CUDA Render Profile ==========\n"
        "Resolution       : %d x %d\n"
        "SPP              : %d\n"
        "Max Depth        : %d\n"
        "HDR Image Size   : %.2f MiB\n"
        "-----------------------------------------\n"
        "Kernel Time      : %.4f ms\n"
        "Host Call Time   : %.4f ms\n"
        "D2H Time         : %.4f ms\n"
        "GL Upload Time   : %.4f ms\n"
        "End-to-End Time  : %.4f ms\n"
        "-----------------------------------------\n"
        "D2H Bandwidth    : %.2f GB/s\n"
        "Upload Bandwidth : %.2f GB/s\n"
        "Transfer Ratio   : %.2f %%\n"
        "Update Rate      : %.2f Hz\n"
        "VSync            : %s\n"
        "=========================================\n\n",

        width,
        height,

        cuda_settings.spp,
        cuda_settings.max_depth,

        image_mib,

        profile.kernel_ms,
        profile.render_cpu_ms,
        profile.download_ms,
        profile.upload_ms,
        profile.total_ms,

        download_bandwidth,
        upload_bandwidth,
        transfer_percentage,
        update_rate,

        vsync_enabled ? "ON" : "OFF"
    );
}
