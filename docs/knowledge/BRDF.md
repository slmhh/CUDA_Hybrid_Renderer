# BRDF

\*\*BRDF（Bidirectional Reflectance Distribution Function，双向反射分布函数）\*\*是计算机图形学中描述物体表面如何反射光线的数学函数。

简单来说：

**给定一束入射光的方向和一个观察方向，BRDF 描述光线从入射方向反射到观察方向的能力。**

它是 PBR、光线追踪（Ray Tracing）和路径追踪（Path Tracing）的核心基础之一。

## **1. 为什么需要 BRDF？**

假设有一束光照射到一个物体表面。

[Introduction to Rendering](https://images.openai.com/static-rsc-4/hU3Guu4xZZTazAaVxDFHYCv59UoZX3I_pojT9gU0WMX1f_GPG82ptVTVZG2qA9MdVRAvrKnKjSXisc0jCuaOo4s-a9vkmddh2cdaqZ7nqv70WuQJPzdmPHVzNIDK0zCoA8yzchCV2AhhT1Z1_Mf-9floSc0kEIEi0wI7mft8PAY?purpose=inline)

[nccastaff.bournemouth.ac.uk](https://nccastaff.bournemouth.ac.uk/jmacey/Lectures/Rendering/?utm_source=chatgpt.com)

光线到达表面后，可能发生：

- 漫反射：向很多方向散射。
- 镜面反射：集中向特定方向反射。
- 折射：进入物体内部（折射通常由 BTDF 描述，而不是 BRDF）。

不同材质的反射行为不同：

| 材质 | 反射特征       |
| -- | ---------- |
| 粉笔 | 以漫反射为主     |
| 塑料 | 漫反射 + 镜面反射 |
| 镜子 | 强镜面反射      |
| 金属 | 有颜色的镜面反射   |

BRDF 就是用数学方式描述这些差异。

## **2. BRDF 的数学定义**

BRDF 通常记为：

$$ f_r(\omega_i,\omega_o) $$

其中：

- $\omega_i$：入射光方向（Incident Direction）。
- $\omega_o$：出射光方向（Outgoing Direction）。
- $f_r$：BRDF 的值。

它的正式定义为：

$$ \boxed{ f_r(\omega_i,\omega_o) = \frac{dL_o(\omega_o)} {dE_i(\omega_i)} } $$

这里：

- $L_o$：出射辐射亮度（Outgoing Radiance）。
- $E_i$：入射辐照度（Incident Irradiance）。

直观理解：BRDF 衡量单位入射辐照度对某个出射方向辐射亮度的贡献。

BRDF 的单位是：

$$ sr^{-1} $$

即每球面度。

## **3. BRDF 有哪些组成部分？**

最常见的材质模型会把反射分成两部分：

[MiniRT Shading Algorithms — Part 2 | by İrem Öztimur | Medium](https://images.openai.com/static-rsc-4/fmAlzipyfC3G2Fk1Vq7oSIUAAN0FqgFG0pAUnccTZ2Uk_7gM1moE5LqBbzoa3GLUtxzKwib_mrDxe2pQcSk5L0Mi6SCa68fLYX7KUa5yo6BIcTXWqGm1hP2LUlwHuNyhzMo9JEh2iM7VphBFSjzyrO28VzRQJ5jA1qoPomIeUFk?purpose=inline)

**Diffuse BRDF（漫反射）**

光线向多个方向散射，常见模型是 Lambertian。

[杂散光分析中的BRDF(双向反射分布函数)、ABg模型_杂散光分析_正势利](https://images.openai.com/static-rsc-4/4YIY8I52fMYpkrAhIk5x2sMMN1Ph59yHRMyW-mlLkxlWOxND21Ny6aGicOXjUDZ344MMAe9CFP2cDRaSk5hGMhm93UOnVlzCsNJsROMTeJ1JiqePcBYhU-99cV9rfaukTsJmxF5Y-EhEj_HYEnxCQ1wZayBvFPSepTAzccepPxY?purpose=inline)

**Specular BRDF（镜面反射）**

光线主要集中在特定方向，常见模型是 Cook-Torrance。

因此，一个常见的 PBR BRDF 可以写成：

$$ f_r=f_{\text{diffuse}}+f_{\text{specular}} $$

其中：

- 漫反射部分负责物体表面的基础颜色。
- 镜面反射部分负责高光和反射。

注意，这里的两部分需要按照金属度、菲涅耳效应等进行适当的权重分配，不能简单地无条件相加。

## **4. BRDF 和渲染方程有什么关系？**

这是非常重要的一点。

BRDF 本身只描述材质的反射特性，它并不负责计算场景中所有光线的贡献。

真正计算物体最终接收到多少光，需要使用 **Rendering Equation（渲染方程）**：

$$ \boxed{ L_o(p,\omega_o)= L_e(p,\omega_o)+ \int_{\Omega} f_r(p,\omega_i,\omega_o) L_i(p,\omega_i) (\mathbf n\cdot\omega_i) d\omega_i } $$

我们拆开看：

| 部分                           | 含义          |
| ---------------------------- | ----------- |
| $L_o$                    | 最终出射光       |
| $L_e$                    | 物体自身发出的光    |
| $f_r$                    | BRDF，材质反射能力 |
| $L_i$                    | 入射光         |
| $\mathbf n\cdot\omega_i$ | 入射角余弦项      |
| $\int_\Omega$           | 对整个入射半球积分   |

这里的积分表示：把所有可能方向的入射光对当前出射方向的贡献累加起来。

[렌더링 방정식 (Rendering Equation)](https://images.openai.com/static-rsc-4/ZHT57saOXrvzwLQWpW44-4l2kBh6uUgJVum9Ssq9_Sdb7b_PmtND_8_Fe2DoF7BAG8uINBVhPPitUz42BtsXnE5eqZLpmPJvqk_9tI5lVyUmEvknM0BK9ZERfP11YT2Mdjoj9SDmtuGw4rVEPQnQVRDbjOH1ogJM2DgS6sEw968?purpose=inline)

[pjessesco.tistory.com](https://pjessesco.tistory.com/50?utm_source=chatgpt.com)

这也解释了为什么 Path Tracing 需要不断追踪光线：它实际上是在用 Monte Carlo 方法近似求解这个积分。

## **5. 常见 BRDF 模型**

| BRDF 模型       | 主要用途         |
| ------------- | ------------ |
| Lambertian    | 理想漫反射        |
| Phong         | 经验型镜面反射      |
| Blinn-Phong   | 改进的经验型镜面反射   |
| Cook-Torrance | 基于微表面理论的镜面反射 |
| Oren-Nayar    | 粗糙表面的漫反射     |

其中，Cook-Torrance 是现代 PBR 中非常重要的模型。



# 扩展：Cook-Torrance BRDF

**Cook-Torrance BRDF 是一种基于微表面理论（Microfacet Theory）的双向反射分布函数，用来描述光线照射到物体表面后，如何向不同方向反射。**

它是现代 PBR（Physically Based Rendering）渲染中最常用的镜面反射模型之一。

你可以先这样理解：

- PBR Material：描述物体是什么材质（粗糙度、金属度、基础颜色等）。
- Cook-Torrance BRDF：根据材质参数和光线方向，计算光线如何反射。
- 渲染方程：把来自不同方向的光照贡献累加起来，得到最终颜色。

## **1. 为什么需要 Cook-Torrance？**

假设有两个球体：

[KEŞFET EĞİTİM VE PSİKOLOJİ | Psikolojik danışman  Bilgi Alın, Randevu Oluşturun | Erzurum  | Psikoloji | Psikolojik Danışman | Psikolog | Oyun |](https://images.openai.com/static-rsc-4/he8B4uFUJ-6h8QwkWS0674m2_Xh6FPBlk5m7C-IQUy2xK46y6o5Ev8CztFSOb7yPCrQoxJlPIdFBNMaJgQY5t0PmcGcdnpJw-8c4kAURkbXXoSMts4lSpbE5CCDPq1EaBd1KtcR9_aIi8KpyUypvyHAGMboGJ9x1-DNR4j2vDV0?purpose=inline)

**粗糙表面**

光线向多个方向散射，高光范围较大，反射模糊。

[スタジオ照明のチュートリアル](https://images.openai.com/static-rsc-4/CSEvStvjtJbVqeY14Za4Y4dzh6TgcApLfDl208Z1XU676QX22wbjkB4CB5UertqR778vjr4vJvdzmslLzy_6Dio1kOi8TvldVS9BUFBbuxXjWvM52t8mXI6qRlFUwfomUMIpNMT0aNgE9ZBlcIHtf8CfCiqfZ5DA88ge2hq7ThU?purpose=inline)

**光滑表面**

光线集中向特定方向反射，高光明显，反射清晰。

如果只使用简单的 Lambertian 漫反射模型，就无法很好地描述这些镜面反射现象。

Cook-Torrance 就是为了解决这个问题。

它基于一个重要思想：

**真实物体的表面并不是绝对光滑的，而是由大量微小的微表面（Microfacets）组成的。**

[Physically Based Rendering | Unity Shader Code Basics 07](https://images.openai.com/static-rsc-4/0QWbDRr5DZbRLZV8VFlrlRS5QQj1qDhNxZ3QfMIxWHpAOL6BnSPHLPvyLg9SVB03YmdW6M9T5QRMIUIhhQisXaxksx5Vcu3j6aPNBxcf6oniYfdGGqglZM19CUpzzNxx_L_CJkQd0o7b4QH3D_CQK1kptf1EDDtd8vaGFBlxTjw?purpose=inline)

[danielilett.com](https://danielilett.com/2026-04-28-tut10-07-pbr/?utm_source=chatgpt.com)

每个微表面都有自己的法线方向：

- 表面越光滑，微表面的法线越集中。
- 表面越粗糙，微表面的法线分布越分散。

因此，粗糙度会直接影响镜面反射的形状和强度。

## **2. Cook-Torrance 的核心公式**

Cook-Torrance BRDF 通常写成：

$$ f_{\text{spec}}(l,v)= \frac{D(h)F(v,h)G(l,v,h)} {4(n\cdot l)(n\cdot v)} $$

其中：

| 符号      | 名称                           | 含义     |
| ------- | ---------------------------- | ------ |
| $D$ | Normal Distribution Function | 法线分布函数 |
| $F$ | Fresnel Term                 | 菲涅耳反射项 |
| $G$ | Geometry Function            | 几何遮蔽项  |
| $n$ | Normal                       | 宏观表面法线 |
| $l$ | Light Direction              | 入射光方向  |
| $v$ | View Direction               | 观察方向   |
| $h$ | Halfway Vector               | 半程向量   |

这里的 $h$ 非常重要：

$$ h=\frac{l+v}{\\|l+v\\|} $$

它是光线方向和观察方向之间的中间方向。

下面重点看三个组成部分。

## **3. 三个核心组成部分**

### **3.1 D：法线分布函数（NDF）**

它描述微表面的法线如何分布。

换句话说：

**有多少微表面的法线方向恰好能够让光线反射到观察者眼中？**

常见实现是 GGX（Trowbridge-Reitz）：

$$ D_{\text{GGX}}(n,h)= \frac{\alpha^2} {\pi\left[(n\cdot h)^2(\alpha^2-1)+1\right]^2} $$

其中：

$$ \alpha = roughness^2 $$

注意，这里通常使用平方后的粗糙度作为 GGX 参数。

[Physically Based Rendering—Wolfram Documentation](https://images.openai.com/static-rsc-4/EgFyO_M8w8gMa5hF4Azv27NLG3i__OTTI6J8xkdg1dcqc-QYZRAxvB4R16NnCp-xjG6-HbeOwR6KO1_0KporT6wdnOoOtpSFfPSlCxvsQBx3Ke_o2To-jTT2l0FQxR7drtCbQyiVhDF6rH3QlNkH8_kQ_-mnV-Ko8OEY0sGxNJE?purpose=inline)

[reference.wolfram.com](https://reference.wolfram.com/language/tutorial/PhysicallyBasedRendering.html?utm_source=chatgpt.com)

直观上：

- Roughness 小：微表面法线集中，高光尖锐。
- Roughness 大：微表面法线分散，高光宽广。

### **3.2 F：菲涅耳项（Fresnel）**

它描述反射率如何随着观察角度变化。

一个很常见的现象：

从正面看水面，可以看到水底；从接近掠射角的方向看水面，反射就会变得明显。

这就是菲涅耳效应。

实时渲染中经常使用 Schlick Fresnel 近似：

$$ F=F_0+(1-F_0)(1-v\cdot h)^5 $$

其中：

- $F_0$：正入射时的反射率。
- $v\cdot h$：观察方向与半程向量的夹角余弦。

对于常见非金属，$F_0$ 通常约为 0.04。

金属的 $F_0$ 则由金属本身的光学性质决定，并且通常具有 RGB 颜色。

[Adobe Learn - Learn Substance 3D Designer The PBR Guide - Part 1](https://images.openai.com/static-rsc-4/Nbe8gkOppB0QMlCTbI_2odOfdV23UG4pqix_3Jw0vT29DSc5_yFIAScFWZMY-fj4X9nEcppq7ha10ls86hDR6jM8fBbfuanIxYOfe9O4YABbJzfpN6sGzMyNpE_V1fPST0b6iMl_vWsdcLzoG-7m4PBj9uEsI8d6JHKJIBAD9ck?purpose=inline)

[adobe.com](https://www.adobe.com/learn/substance-3d-designer/web/the-pbr-guide-part-1?utm_source=chatgpt.com)

### **3.3 G：几何遮蔽项（Geometry Function）**

它描述微表面之间的遮挡问题。

例如：

[Lý thuyết về Rendering và Shading dựa trên Vật lý](https://images.openai.com/static-rsc-4/2ZIGGOVGZRhPbiIyC7SAciPbe1_BYUSaURPpHlHreU0Gp884_CSQSC6hd5gV1jl7NaMibO8BZFecMYe3VkjP-4wzExLBY2cXK6oLbFHa5q09EoTu3CM0bF2nwydkPDtYt_yuO9b1onRB1r1cj_KBkLOoUAfNP50aro3lDHiHIBs?purpose=inline)

[vietcad.com](https://vietcad.com/bai-viet/tech-blog/ly-thuyet-ve-rendering-va-shading-dua-tren-vat-ly?utm_source=chatgpt.com)

当表面非常粗糙时：

- 一部分微表面会遮挡其他微表面。
- 入射光可能无法到达某些微表面。
- 反射光可能无法从表面逃逸。

G 就是用来描述这些遮挡和阴影效应的。

常见实现是 Smith Geometry Function，通常配合 GGX 使用。

## **4. 三者如何配合？**

可以把 Cook-Torrance 理解成三个问题：

D · 法线分布

**哪些微表面能够把光反射到观察者方向？**

决定高光的形状和分布。

F · 菲涅耳效应

**这些微表面有多少光能够反射？**

决定反射率随观察角度的变化。

G · 几何遮蔽

**这些微表面是否被其他微表面遮挡？**

决定微表面之间的遮挡损失。

三者相乘，再除以几何归一化因子，就得到了 Cook-Torrance 镜面反射 BRDF。
