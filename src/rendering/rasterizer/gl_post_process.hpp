#ifndef GL_POST_PROCESS_HPP
#define GL_POST_PROCESS_HPP

// ================= 后处理顶点着色器 =================
inline constexpr const char* post_vertex_shader_source = R"(
#version 330 core

out vec2 v_uv;

// 是否需要垂直翻转纹理坐标
uniform bool u_flip_y;

void main() {

    // 使用三个顶点覆盖整个屏幕
    vec2 positions[3] = vec2[3](
        vec2(-1.0, -1.0),
        vec2( 3.0, -1.0),
        vec2(-1.0,  3.0)
    );

    vec2 position = positions[gl_VertexID];

    // NDC 坐标转换为 UV 坐标
    v_uv = position * 0.5 + 0.5;

    // CUDA 图像的第一行位于图像顶部
    if (u_flip_y) {
        v_uv.y = 1.0 - v_uv.y;
    }

    gl_Position = vec4(position, 0.0, 1.0);
}
)";

    // ================= 后处理片段着色器 =================
inline constexpr const char* post_fragment_shader_source = R"(
    #version 330 core

    in vec2 v_uv;

    out vec4 out_color;

    // 第一遍渲染生成的 HDR 纹理
    uniform sampler2D u_hdr_texture;

    // 曝光补偿，单位为档
    uniform float u_exposure_ev;

    // 是否启用 Tone Mapping
    uniform bool u_tone_mapping;

    // 当前材质调试模式
    uniform int u_debug_mode;

    // Reinhard 色调映射
    vec3 tone_map_reinhard(vec3 hdr_color) {
        return hdr_color / (vec3(1.0) + hdr_color);
    }

    // 线性 RGB 转换为 sRGB
    vec3 linear_to_srgb(vec3 color) {
        color = max(color, vec3(0.0));

        vec3 low = 12.92 * color;

        vec3 high =
            1.055 * pow(color, vec3(1.0 / 2.4))
            - 0.055;

        return mix(
            high,
            low,
            lessThanEqual(color, vec3(0.0031308))
        );
    }

    void main() {
        // 读取第一遍渲染的颜色
        vec4 hdr_sample = texture(u_hdr_texture, v_uv);

        // 当前示例用 alpha=0 标记没有模型覆盖的背景
        // 保持原来窗口的背景颜色
        if (hdr_sample.a == 0.0) {
            out_color = vec4(0.08, 0.10, 0.14, 1.0);
            return;
        }

        vec3 color = max(hdr_sample.rgb, vec3(0.0));

        // 粗糙度、金属度直接显示原始参数
        if (u_debug_mode == 2 || u_debug_mode == 3) {
            out_color = vec4(color, 1.0);
            return;
        }

        // 仅对正常 PBR 光照结果执行曝光和色调映射
        if (u_debug_mode == 0) {

            // EV 每增加 1，曝光亮度翻倍
            float exposure = exp2(u_exposure_ev);

            color *= exposure;

            // 压缩高动态范围
            if (u_tone_mapping) {
                color = tone_map_reinhard(color);
            }
        }

        // 正常光照和基础颜色视图都需要 sRGB 编码
        out_color = vec4(
            linear_to_srgb(color),
            1.0
        );
    }
)";

#endif