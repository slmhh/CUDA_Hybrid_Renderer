# **Möller–Trumbore 射线-三角形求交算法**

Möller–Trumbore（简称 MT）算法是一种经典的**射线与三角形求交（Ray-Triangle Intersection）算法**，广泛应用于光线追踪（Ray Tracing）。它由 Tomas Möller 和 Ben Trumbore 于 1997 年提出。

MT 算法可以直接求出：

- 是否发生相交。
- 射线参数 $t$。
- 三角形的重心坐标 $u,v$。
- 交点位置。

它的优势是：**不需要先求出三角形所在平面的方程，再单独计算交点，而是通过一个&#x20;**$3\times3$**&#x20;线性方程组直接求解，计算过程紧凑，非常适合 GPU 实现。**

## **1. 问题定义**

假设场景中存在一个三角形$ \triangle ABC $,以及一条射线:

$$ R(t)=O+tD $$

其中：

- $O$：射线起点（Origin）。
- $D$：射线方向（Direction）。
- $t$：射线参数。
- $R(t)$：射线上的点。

[Hardware accelerated ray-triangle intersection - File Exchange - MATLAB Central](https://images.openai.com/static-rsc-4/H4iWdviWB-lpKUlg_D0FmmM_4yILcLqWpUNG0TK_2baC9OC18bvQF4QsQZ4R-t0VfyLKLOVHmYWdhJXoCy2SKbsWWky5ssmKIbykgp0D9-555b7gnQqqHbOEBWs8Qdm4gD8rBXPJakqN-HjvTissdJp2WNIqjkCH7hpGdOrDJF0?purpose=inline)

[jp.mathworks.com](https://jp.mathworks.com/matlabcentral/fileexchange/49670-hardware-accelerated-ray-triangle-intersection?utm_source=chatgpt.com)

我们的目标是求解：

$$ R(t)=P $$

其中 $P$ 是三角形内部的交点。

但这里有三个条件：

1. 交点必须在射线上，而不是射线反方向。
2. 交点必须位于三角形所在平面上。
3. 交点必须位于三角形内部，而不是三角形平面上的其他位置。

MT 算法通过一次方程求解，同时满足这三个条件。

## **2. 将问题转化为数学方程**

首先，我们回顾射线方程：

$$ \boxed{R(t)=O+tD} $$

然后观察三角形。

一个三角形内部的点，可以用重心坐标表示：

$$ \boxed{P=A+u(B-A)+v(C-A)} $$

这意味着：

- $u$ 表示沿着 AB 方向的权重。
- $v$ 表示沿着 AC 方向的权重。
- $1-u-v$ 表示 A 对应的权重。

因此，一个三角形内部的点可以由两个参数 $u,v$ 确定。

现在，我们要求射线上的点与三角形上的点重合：

$$ O+tD=A+u(B-A)+v(C-A) $$

整理：

$$ \boxed{ tD-u(B-A)-v(C-A)=A-O } $$

这是一个包含三个未知数的三元一次方程组：

$$ \boxed{t,\ u,\ v} $$

我们可以通过求解这个方程组得到射线与三角形的交点。

## **3. 写成矩阵形式**

为了方便推导，定义：

$$ E_1=B-A $$

$$ E_2=C-A $$

$$ S=O-A $$

整理：

$$ tD-uE_1-vE_2=-S $$

两边乘以 -1：

$$ \boxed{ -tD+uE_1+vE_2=S } $$

展开，写成矩阵：

$$
\begin{bmatrix}
-D_x & E_{1x} & E_{2x} \\
-D_y & E_{1y} & E_{2y} \\
-D_z & E_{1z} & E_{2z}
\end{bmatrix}
\begin{bmatrix}
t \\
u \\
v
\end{bmatrix}
=
\begin{bmatrix}
S_x \\
S_y \\
S_z
\end{bmatrix}
$$

所以，本质上 MT 算法就是求解一个 $3\times3$ 线性方程组。

不过，直接使用矩阵求逆并不是最好的实现方式。

MT 算法利用向量叉积和点积，将这个方程组展开成了一组计算量较小的表达式。

## **4. Möller–Trumbore 算法推导**

$$ tD = -S+uE_1+vE_2 $$

### **第一步：计算辅助向量 H**

两边与 $E_2$ 做叉积：

$$ t(D\times E_2) = -S\times E_2+u(E_1\times E_2) + v(E_2 \times E_2) $$

由于：

$$ E_2\times E_2=0 $$

有一个 $vE_2$ 项，它与 $E_2$ 做叉积后自然消失了：

$$ t(D\times E_2) = -S\times E_2+u(E_1\times E_2)$$

两边再与 $E_1$ 做点积：

$$ t((D \times E_2) \cdot E_1) = -(S\times E_2)\cdot E_1  + u(E_1 \times E_2) \cdot E_1$$

因为：

$$ (E_1\times E_2)\cdot E_1=0 $$

所以：
$$ t((D \times E_2) \cdot E_1) = -(S\times E_2)\cdot E_1  $$

利用混合积的轮换不变性以及叉乘的反对称性：

$$ (S\times E_2)\cdot E_1 = (E_2\times E_1) \cdot S=-(E_1 \times E_2) \cdot S $$

因此：

$$ t((D \times E_2)\cdot E_1)=(E_1\times E_2) \cdot S$$

于是：

$$ \boxed{ t=\frac{(E_1 \times E_2) \cdot S}{(D \times E_2) \cdot E_1} } $$

不过，我们还需要求出 $u,v$。

### **第二步：计算重心坐标 u,v**

回到原方程：

$$ tD=-S+uE_1+vE_2 $$

移项：

$$uE_1 = S + tD - vE_2 $$

两边与 $E_2$ 做叉积：

$$ u(E_1 \times E_2) = S \times E_2 + t(D \times E_2)$$

两边与$D$做点积：

$$ u(E_1 \times E_2) \cdot D = (S \times E_2) \cdot D$$

得到：

$$ u=\frac{(S \times E_2) \cdot D}{(E_1 \times E_2) \cdot D} $$

整理：
$$\boxed{u=\frac{(D \times E_2) \cdot S}{(D \times E_2) \cdot E_1}}$$

同理可得：

$$ v=\frac{(S \times E_1) \cdot D}{(E_2 \times E_1) \cdot D} $$

整理：
$$ \boxed{v=\frac{(S \times E_1) \cdot D}{(D \times E_2) \cdot E_1}} $$


## **5. 最终算法公式**

将上面的推导整理，得到经典 Möller–Trumbore 算法：

$$ \boxed{ \begin{aligned} u&=f(S\cdot H)\\\ v&=f(D\cdot Q)\\\ t&=f(E_2\cdot Q) \end{aligned} } $$

其中：

$$ H=D\times E_2 $$

$$ Q=S\times E_1 $$

$$ a=E_1\cdot H,\quad f=\frac1a $$

这里的 $u,v$ 就是三角形的两个重心坐标，第三个重心坐标为：

$$ \boxed{w=1-u-v} $$

## **6. 如何判断是否相交？**

求出 $t,u,v$ 还不够，我们需要检查它们是否满足几何条件。

### **6.1 判断射线是否与三角形平面平行**

首先：

$$ a=E_1\cdot(D\times E_2) $$

如果：

$$ |a|<\varepsilon $$

说明三角形退化，或者射线与三角形所在平面平行（数值上近似平行）。

此时通常直接判定没有有效交点。

### **6.2 判断交点是否位于三角形内部**

根据重心坐标的性质：

$$ u\geq 0 $$

$$ v\geq 0 $$

$$ u+v\leq 1 $$

三个条件必须同时成立。

为什么？

因为三角形的三个重心权重分别是：

$$ (1-u-v,u,v) $$

它们必须全部非负。

### **6.3 判断交点是否位于射线正方向**

射线方程为：

$$ R(t)=O+tD $$

所以：

- $t>0$：位于射线正方向。
- $t=0$：位于射线起点。
- $t<0$：位于射线反方向。

在 Path Tracer 中，通常还会设置：

$$ t_{\min}<t<t_{\max} $$

例如，$t_{\min}$ 用于避免与当前表面发生自相交，$t_{\max}$ 用于限制搜索范围。

最终判定条件：
$$
\boxed{
\begin{cases}
|a|\geq\varepsilon\\
0\leq u\leq 1\\
0\leq v\\
u+v\leq 1\\
t_{\min} < t < t_{\max}
\end{cases}
}
$$


## **7. MT 算法与重心坐标的关系**

这是你学习这个算法时最值得记住的联系。

MT 算法求出的不是普通的三维交点坐标，而是：

$$ (t,u,v) $$

它们分别代表：

| 参数          | 含义           |
| ----------- | ------------ |
| $t$     | 交点在射线上的参数    |
| $u$     | 顶点 B 对应的重心权重 |
| $v$     | 顶点 C 对应的重心权重 |
| $1-u-v$ | 顶点 A 对应的重心权重 |

因此，交点可以写成：

$$ \boxed{ P=(1-u-v)A+uB+vC } $$

也就是说，**MT 算法在求射线与三角形交点的同时，还顺便求出了交点的重心坐标。**

这也是它非常适合计算机图形学的原因。
