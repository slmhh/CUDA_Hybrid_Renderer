**GGX（Trowbridge-Reitz Distribution）是 PBR 中一种常用的微表面法线分布模型。它的函数用于计算微表面的法线分布情况，从而决定镜面高光的形状、宽度和强度。**

它是 Cook-Torrance BRDF 中的一个重要组成部分，通常称为 **NDF（Normal Distribution Function，法线分布函数）**。

## **1. 先理解 GGX 要解决什么问题**

真实物体的表面并不是绝对平整的。即使肉眼看起来很光滑，微观上仍然存在大量细小的凸起和凹陷。

[Physically-based rendering: materials](https://images.openai.com/static-rsc-4/OUPPGUgvBabMnTN8okAcDZz9x9fHqeAseDbK4nbmTTrbJBtUOsxpDT6GkB7KCIobXqmbbv03F2SqdnQHgom7T76CTqb_uxwaRtkB25Cg0M8eMiwo6--p0VSMIpvY3aRC_NcKR09V8mYHq1rFqH0SYs8JeZvRGWe_9G6SnsOe3Ss?purpose=inline)

[sygi.xyz](https://sygi.xyz/posts/2021-12-01-pbr-materials.html?utm_source=chatgpt.com)

我们可以把物体表面想象成由大量微小平面组成：

- 每个微小平面都有自己的法线。
- 不同微小平面的法线方向不完全相同。
- 这些法线方向的分布决定了光线如何形成镜面高光。

例如：

[Sphere Light | Adobe Substance 3D Designer](https://images.openai.com/static-rsc-4/YptnZ-PRE3SYFatcKYj1FgapKhnMZtIJ4qJR3PuT6y8Qmrh2F1pglbjMoacb9VAYuCu7G2bT9Vy8GhMIP-9iM59XTnF2vsAi_McuLXlSbR_MI9uJqUcQ_OWXS_IxxbEoLGIzG1tJlNwtT9cLTMh9liOmEqnsnaNvIYI0jzu7dVM?purpose=inline)

**低粗糙度**

微表面法线比较集中，高光比较尖锐。

[What is a Roughness Map? A PBR Texture Guide | CraftPBR](https://images.openai.com/static-rsc-4/fN-ULDgU5mHHmxv4frz0r5-Iw4BmQm4nu9gQ5ve1oJSB61twrl_di1OEulVCFQvKoU-F6ttTz62MAntxXNjBNGMsPQc_0FY0APStDNmovA17hnDLvvlM_UIlmXBMcr9Tvz9F8bpuCyDeabCLzu2_92aBTWDzYkh6tk5X8g0Yahc?purpose=inline)

**高粗糙度**

微表面法线比较分散，高光比较宽广。

GGX 就是用数学函数描述这种法线分布的。

## **2. GGX 的数学公式**

常见的 GGX NDF 公式：

$$ \boxed{ D_{\mathrm{GGX}}(N,H,\alpha)= \frac{\alpha^2} {\pi\left[ (N\cdot H)^2(\alpha^2-1)+1 \right]^2} } $$

其中：

| 符号           | 含义                   |
| ------------ | -------------------- |
| $N$      | 物体表面的宏观法线            |
| $H$      | 半程向量（Halfway Vector） |
| $\alpha$ | 微表面分布的粗糙度参数          |
| $D$      | 微表面法线分布密度            |

这里：

$$ H=\frac{L+V}{\\|L+V\\|} $$

- $L$：入射光方向。
- $V$：观察方向。
- $H$：入射光和观察方向的中间方向。

为什么要用半程向量？

因为对于理想镜面反射，能够把入射光反射到观察方向的微表面，其法线应该与半程向量 $H$ 对齐。

所以我们需要计算有多少微表面的法线接近 $H$。

这就是 GGX 的作用。

## **3. Roughness 和 Alpha 是什么关系？**

在 PBR 中，通常材质提供的是：

$$ roughness\in[0,1] $$

而 GGX 公式使用的是：

$$ \boxed{\alpha=roughness^2} $$

例如：

| Roughness | Alpha |
| --------- | ----- |
| 0.1       | 0.01  |
| 0.2       | 0.04  |
| 0.5       | 0.25  |
| 0.8       | 0.64  |
| 1.0       | 1.0   |

为什么要平方？

这是常用的参数映射方式，让材质的粗糙度控制更加符合视觉感知，并且与常见 GGX 实现保持一致。

注意：有些 GGX 公式或采样算法内部还会使用 $\alpha^2$，所以实现时要注意变量定义，避免重复平方。

## **4. GGX 函数具体计算什么？**

我们看公式：

$$ D= \frac{\alpha^2} {\pi[(N\cdot H)^2(\alpha^2-1)+1]^2} $$

假设：

$$ N\cdot H=1 $$

这意味着半程向量和表面法线完全一致。

此时：

$$ D=\frac{1}{\pi\alpha^2} $$

当粗糙度越低，$\alpha$ 越小，峰值就越高。

这意味着微表面法线更加集中在宏观法线附近。

反过来，粗糙度越高，分布越分散，高光也就越宽。

## **5. CUDA 中如何实现 GGX？**

你可以直接在自己的 `brdf.cuh` 中实现：

```
__device__ float DistributionGGX(
    float3 N,
    float3 H,
    float roughness
) {
    float a = roughness * roughness;
    float a2 = a * a;

    float NdotH = fmaxf(dot(N, H), 0.0f);

    float denom = NdotH * NdotH * (a2 - 1.0f) + 1.0f;

    return a2 / (CUDART_PI_F * denom * denom);
}
```

这里有一个值得注意的细节：

```
float a = roughness * roughness;
float a2 = a * a;
```

也就是说：

$$ a=roughness^2 $$

$$ a2=roughness^4 $$

公式分子中的 $\alpha^2$ 就是这里的 `a2`。

## **6. GGX 在 Cook-Torrance 中的位置**

回顾一下 Cook-Torrance BRDF：

$$ f_{\mathrm{spec}}= \frac{DGF}{4(N\cdot L)(N\cdot V)} $$

其中：

**D：GGX NDF**

决定微表面法线分布，影响高光形状。

**G：Smith Geometry**

描述微表面之间的遮挡和阴影。

**F：Fresnel-Schlick**

描述反射率随观察角度的变化。

这三个函数结合起来，构成现代 PBR 中非常经典的镜面反射模型。