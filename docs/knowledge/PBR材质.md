**PBR 材质数据结构（PBR Material Data Structure）**，简单来说，就是在渲染引擎中，用一组参数描述一个物体表面如何与光线发生相互作用的数据结构。

PBR 是 **Physically Based Rendering（基于物理的渲染）**。

例如，你的 CUDA 光线追踪项目中有一个奶龙模型，它的不同部位可能具有不同的材质：

- 皮肤：黄色、比较光滑，有一定高光。
- 眼睛：黑色、非常光滑，具有较强的镜面反射。
- 嘴巴：颜色偏红，表面比较粗糙。

这些属性就需要通过材质数据结构来描述。

## **1. PBR 材质包含什么？**

现代实时渲染中，最常见的是 **Metallic-Roughness（金属度-粗糙度）工作流**。

核心参数通常有以下几个：

[PBR textures | Documentation - Roblox Creator Hub](https://images.openai.com/static-rsc-4/x3HJnWiU9hoMXzAu783xEtldZYaTlzoRv9K2RAqyTWZCr5ROvaQ9sFyfWWvmkFGNNN3zzYr16Cwq2KdmbB0p24U3J_c_6LzmDvaaOXL8Xt5m7kW3T0toUGnT8qebQgQwDTTiSiU0WFRW13RBAmMj18PMvAFRFcFxWsoSBMrzQbU?purpose=inline)

**Base Color（基础颜色）**

表示物体表面的基础颜色，也叫 Albedo（反照率）。

例如：黄色奶龙皮肤可以设置为 RGB(1.0, 0.8, 0.1)。

[What is a Roughness Map? A PBR Texture Guide | CraftPBR](https://images.openai.com/static-rsc-4/fN-ULDgU5mHHmxv4frz0r5-Iw4BmQm4nu9gQ5ve1oJSB61twrl_di1OEulVCFQvKoU-F6ttTz62MAntxXNjBNGMsPQc_0FY0APStDNmovA17hnDLvvlM_UIlmXBMcr9Tvz9F8bpuCyDeabCLzu2_92aBTWDzYkh6tk5X8g0Yahc?purpose=inline)

**Roughness（粗糙度）**

描述表面微观结构的粗糙程度。

- 0.0：非常光滑，反射清晰。
- 1.0：非常粗糙，反射模糊。

[Khronos Render Fidelity](https://images.openai.com/static-rsc-4/F4xTAwpyuty2AqQC32Ct-imoJkrR2ENZuczTPAgfJpOcZGU-AVKMVrgWaLTaDX0X-oSE8pTGVbM-aagXa8ALoMBxFwNAJO5GEwYWKRqBeUJumRrN0VLDPcDBksIqV1uwmYzUI54y7au1TIhNFtZygfypYP6m6cDHBIGUeh2lAYw?purpose=inline)

**Metallic（金属度）**

描述材质是否具有金属属性。

- 0.0：非金属，例如塑料、木头、皮肤。
- 1.0：金属，例如铁、铜、金。

[Asset Explorer — glTF & USD Sample Models](https://images.openai.com/static-rsc-4/VR_uDc72NJgWqgeWolWiSvU8R0l8JhREB7sVu2uDABjUsAXSUVG6mMlsUHWGSuJzTfT1cFTqrM2hpdOlxDerEHO_92G2Bueiv4RJJftXDGt_I0aiVpibEWnzbwgMBrJSj3u7t-u6P0aiG51LqcSQXIx3bBG0QpoVAS1ybcYC8kU?purpose=inline)

**Normal（法线）**

描述表面局部朝向，用于影响光照计算，通常可以通过法线贴图提供细节。

[AO — Omniverse Materials and Rendering](https://images.openai.com/static-rsc-4/-ud7YGENha41eWZUnmZ3uj5wJ4loXq1tPQe0-4AwYZkMnApQcho2HxID-j0vAbCYLczccDtvx7AZ1o9EDrQSBGXgaEqQYZWNLayfIz_jKyEzSaTcMHaq0LV4cl_BbaTFQshH-qJjkgr1ulr0MFbiKwO_dm36q0c3SvFzD5B8yu0?purpose=inline)

**Ambient Occlusion（环境光遮蔽，AO）**

描述表面位置受到周围几何体遮挡的程度，用于增强缝隙、接触区域的阴影细节。

此外，还可能包含：

- Emissive：自发光颜色。
- Opacity / Alpha：透明度。
- IOR：折射率。
- Normal Map：法线贴图。
- Height Map：高度贴图。

## **2. 在 C++ / CUDA 中如何设计？**

你可以先定义一个简单的 PBR 材质结构体：

```
struct PBRMaterial {
    float3 baseColor;

    float metallic;
    float roughness;

    float3 emissive;

    float ao;
};
```

每个物体都可以关联一个材质：

```
struct Shape {
    float3 position;
    float radius;

    int materialId;
};
```

然后维护一个材质数组：

```
std::vector<PBRMaterial> materials;
```

例如：

```
PBRMaterial skin {
    make_float3(1.0f, 0.8f, 0.1f),
    0.0f,
    0.7f,
    make_float3(0.0f, 0.0f, 0.0f),
    1.0f
};

PBRMaterial eye {
    make_float3(0.02f, 0.02f, 0.02f),
    0.0f,
    0.05f,
    make_float3(0.0f, 0.0f, 0.0f),
    1.0f
};
```

实际 CUDA 项目中，还需要考虑结构体的内存布局、对齐方式，以及 CPU 到 GPU 的数据传输。

## **3. PBR 材质数据结构有什么用？**

关键在于：**材质数据结构只是描述材质，真正决定最终像素颜色的是渲染方程和 BRDF。**

例如，PBR 渲染中常用 Cook-Torrance BRDF：

$$ f_r = k_d f_{\text{diffuse}} + k_s f_{\text{specular}} $$

其中：

- $f_{\text{diffuse}}$：漫反射部分。
- $f_{\text{specular}}$：镜面反射部分。
- $k_d,k_s$：漫反射和镜面反射权重。

Metallic、Roughness、Base Color 等参数会参与 BRDF 的计算，最终决定物体在不同光照条件下呈现什么样的外观。

## **4. 和你现有的 Ray Tracing 项目有什么关系？**

你之前的项目使用了 `material.cuh`，其中可能是类似这样的设计：

```
class material {
public:
    virtual bool scatter(...) const = 0;
};
```

这是 Ray Tracing in One Weekend 中比较经典的材质设计方式。

它主要通过不同材质类的 `scatter()` 函数定义光线行为，例如：

- Lambertian：漫反射。
- Metal：金属反射。
- Dielectric：电介质折射。

而 PBR 材质结构体采用的是另一种思路：

| 对比   | 传统 RTW 材质  | PBR 材质          |
| ---- | ---------- | --------------- |
| 核心思想 | 材质类定义散射行为  | 参数描述物理属性        |
| 数据组织 | 多态类        | 通常是结构体          |
| 漫反射  | Lambertian | Diffuse BRDF    |
| 镜面反射 | Metal      | Microfacet BRDF |
| 粗糙度  | 通常单独处理     | 标准参数            |
| 金属度  | 隐含在材质类型中   | 显式参数            |
