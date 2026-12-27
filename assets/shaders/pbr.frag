#version 330 core

// 从顶点着色器接收插值后的属性
in vec2 v_uv;
in vec3 v_world_normal;
in vec3 v_world_position;

out vec4 out_color;

// ================= PBR 材质纹理 =================

// 基础颜色
uniform sampler2D u_base_color_texture;

// 粗糙度
uniform sampler2D u_roughness_texture;

// 金属度
uniform sampler2D u_metallic_texture;

// 三个位分别表示颜色、粗糙度和金属度贴图存在。
uniform int u_texture_mask;

// 无贴图物体使用的线性基础颜色
uniform vec3 u_base_color;

// 无贴图物体的粗糙度
uniform float u_roughness;

// 无贴图物体的金属度
uniform float u_metallic;

// 材质调试显示模式
// 0：正常光照
// 1：基础颜色
// 2：粗糙度
// 3：金属度
uniform int u_debug_mode;

// 球心、点光近似的辐射强度 I = πR²Le 和世界半径。
uniform vec3 u_light_position;
uniform vec3 u_light_intensity;
uniform float u_light_radius;
uniform bool u_emitter;

// 环境光颜色及强度
uniform vec3 u_ambient_color;

// 摄像机的世界空间位置
uniform vec3 u_camera_position;

// 圆周率，用于 BRDF 归一化
const float PI = 3.14159265358979323846;

// GGX 法线分布函数（Normal Distribution Function）
// 描述微表面法线在半程向量 H 附近的分布密度
float ggx_distribution(
    float NdotH,
    float roughness
) {
    // 将感知粗糙度转换为 GGX 分布参数
    float alpha = roughness * roughness;

    // GGX 公式使用 alpha 的平方
    float alpha_squared = alpha * alpha;

    // 法线与半程向量夹角余弦的平方
    float NdotH_squared = NdotH * NdotH;

    // GGX 分母中的括号部分
    float denominator =
        NdotH_squared * (alpha_squared - 1.0)
        + 1.0;

    return alpha_squared /
        (PI * denominator * denominator);
}

// Schlick 菲涅尔近似
// 根据观察方向和微表面法线之间的夹角计算反射率
vec3 fresnel_schlick(
    float VdotH,
    vec3 F0
) {
    // 防止浮点误差导致余弦值超出范围
    float cosine = clamp(VdotH, 0.0, 1.0);

    // 菲涅尔角度因子
    float factor = pow(
        1.0 - cosine,
        5.0
    );

    // 在基础反射率 F0 和完全反射之间插值
    return F0 + (vec3(1.0) - F0) * factor;
}

// GGX-Smith 单方向几何可见性函数
// NdotDirection 可以是 NdotV 或 NdotL
float ggx_smith_g1(
    float NdotDirection,
    float roughness
) {
    float alpha = roughness * roughness;
    float alpha_squared = alpha * alpha;

    float direction_squared =
        NdotDirection * NdotDirection;

    // 计算公式中的平方根部分
    float root = sqrt(
        alpha_squared
        + (1.0 - alpha_squared)
        * direction_squared
    );

    float denominator =
        NdotDirection + root;

    return (2.0 * NdotDirection)
        / denominator;
}

// Smith 几何遮蔽函数
// 同时考虑入射光方向和观察方向的微表面遮挡
float ggx_geometry_smith(
    float NdotV,
    float NdotL,
    float roughness
) {
    // 摄像机方向的可见性
    float G_view =
        ggx_smith_g1(NdotV, roughness);

    // 光源方向的可见性
    float G_light =
        ggx_smith_g1(NdotL, roughness);

    return G_view * G_light;
}

// Cook-Torrance 微表面 BRDF
// 输入方向均为世界空间中的单位向量
vec3 cook_torrance_brdf(
    vec3 N,
    vec3 V,
    vec3 L,
    vec3 base_color,
    float metallic,
    float roughness
) {
    // 法线与观察方向的夹角余弦
    float NdotV = clamp(dot(N, V), 0.0, 1.0);

    // 法线与光源方向的夹角余弦
    float NdotL = clamp(dot(N, L), 0.0, 1.0);

    // 光源或摄像机位于表面背面时，没有直接反射贡献
    if (NdotV <= 0.0 || NdotL <= 0.0) {
        return vec3(0.0);
    }

    // 防止两个方向接近完全相反时归一化零向量
    vec3 half_sum = V + L;

    if (dot(half_sum, half_sum) < 1e-10) {
        return vec3(0.0);
    }

    // 半程向量
    vec3 H = normalize(half_sum);

    float NdotH = clamp(dot(N, H), 0.0, 1.0);
    float VdotH = clamp(dot(V, H), 0.0, 1.0);

    // 将材质参数限制在有效范围内
    metallic = clamp(metallic, 0.0, 1.0);
    roughness = clamp(roughness, 0.04, 1.0);

    // ================= 基础反射率 =================

    // 非金属使用默认的 4% 反射率
    // 金属使用基础颜色作为反射率
    vec3 F0 = mix(
        vec3(0.04),
        base_color,
        metallic
    );

    // ================= 微表面模型 =================

    // D：GGX 法线分布函数
    float D = ggx_distribution(
        NdotH,
        roughness
    );

    // F：Schlick 菲涅尔反射
    vec3 F = fresnel_schlick(
        VdotH,
        F0
    );

    // G：Smith 几何遮蔽
    float G = ggx_geometry_smith(
        NdotV,
        NdotL,
        roughness
    );

    // ================= 镜面反射 =================

    float denominator =
        4.0 * NdotV * NdotL;

    vec3 specular =
        (D * G * F) / denominator;

    // ================= 漫反射 =================

    // 剩余可参与漫反射的能量比例
    vec3 kD =
        (vec3(1.0) - F)
        * (1.0 - metallic);

    vec3 diffuse =
        kD * base_color / PI;

    // 返回完整 BRDF
    return diffuse + specular;
}

void main() {
    if (u_emitter) {
        out_color = vec4(u_base_color, 1.0);
        return;
    }
    // ================= 获取材质属性 =================
    // 每个通道独立回退，允许同一模型混用纯色和部分贴图材质。
    vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
    vec3 base_color = (u_texture_mask & 1) != 0
        ? texture(u_base_color_texture, uv).rgb : u_base_color;
    float roughness = (u_texture_mask & 2) != 0
        ? texture(u_roughness_texture, uv).r : u_roughness;
    float metallic = (u_texture_mask & 4) != 0
        ? texture(u_metallic_texture, uv).r : u_metallic;

    // ================= 材质调试视图 =================

    // 保留线性基础颜色，交给后处理阶段编码
    if (u_debug_mode == 1) {
        out_color = vec4(base_color, 1.0);
        return;
    }

    // 模式 2：将粗糙度映射为灰度
    if (u_debug_mode == 2) {
        out_color = vec4(
            vec3(roughness),
            1.0
        );
        return;
    }

    // 模式 3：将金属度映射为灰度
    if (u_debug_mode == 3) {
        out_color = vec4(
            vec3(metallic),
            1.0
        );
        return;
    }

    // N：表面单位法线
    vec3 N = normalize(v_world_normal);

    // L：表面指向光源的单位方向
    vec3 delta = u_light_position - v_world_position;
    float d2 = dot(delta, delta);
    vec3 L = delta * inversesqrt(max(d2, 1e-12));

    // V：表面指向摄像机的单位方向
    vec3 V = normalize(
        u_camera_position - v_world_position
    );

    // ================= Cook-Torrance PBR =================
    // 当前片段的 BRDF
    vec3 brdf = cook_torrance_brdf(
        N,
        V,
        L,
        base_color,
        metallic,
        roughness
    );

    // 光源方向与表面法线之间的夹角余弦
    float NdotL = max(dot(N, L), 0.0);

    // ================= 直接光照 =================

    // 球外使用 I/d²；球内用 R² 限幅，避免中心奇点。关灯时 I 为零。
    float safe_d2 = max(max(d2, u_light_radius * u_light_radius), 1e-12);
    vec3 direct_light = brdf * u_light_intensity * (NdotL / safe_d2);

    // ================= 环境光 =================

    // 暂时使用常量环境光近似间接漫反射
    // 金属材质的漫反射贡献较少
    vec3 ambient =
        base_color
        * u_ambient_color
        * (1.0 - metallic);

    // ================= 光照合成 =================

    vec3 final_color =
        ambient + direct_light;

    // 将完整的线性 HDR 光照结果写入浮点纹理, 保留大于 1.0 的颜色值
    out_color = vec4(final_color, 1.0);
}
