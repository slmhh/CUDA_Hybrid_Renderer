`yaw_degrees` 是**模型绕 Y 轴旋转的角度，单位是度**。它决定模型在地面平面上的朝向：比如 `0°` 是原始朝向，改成 `34°` 后就绕竖直轴转了 34 度。这个变量是构造 `obj_orientation` 时传入的参数，最后用于计算绕 Y 轴旋转所需的正弦和余弦。

代码里有两次旋转，按顺序进行：先绕 X 轴旋转 `-90°`，把模型从 Z-up 坐标系转到 Y-up；再绕 Y 轴旋转 `yaw_degrees`。

## 从单个点推导旋转公式

把一个三维点写成列向量：

$$
\mathbf p =
\begin{bmatrix}x\\y\\z\end{bmatrix}
$$

绕 **X 轴**旋转角度 $\alpha$ 时，X 坐标不变；Y、Z 坐标在 YZ 平面里按二维旋转。二维旋转公式是：

$$
\begin{bmatrix}y'\\z'\end{bmatrix}
=
\begin{bmatrix}
\cos\alpha & -\sin\alpha\\
\sin\alpha & \cos\alpha
\end{bmatrix}
\begin{bmatrix}y\\z\end{bmatrix}
$$

因此：

$$
\begin{aligned}
x' &= x\\
y' &= \cos\alpha\,y-\sin\alpha\,z\\
z' &= \sin\alpha\,y+\cos\alpha\,z
\end{aligned}
$$

代码中 `up_angle` 就是 $\alpha=-90^\circ$：

```cpp
const float x_after_x = p.x;
const float y_after_x = up_cos * p.y - up_sin * p.z;
const float z_after_x = up_sin * p.y + up_cos * p.z;
```

因为 $\cos(-90^\circ)=0$，$\sin(-90^\circ)=-1$，结果简化为：

$$
(x,y,z)\rightarrow(x,z,-y)
$$

也就是说，原来朝 Z 轴的“上方”被转到了 Y 轴方向。

接着绕 **Y 轴**旋转角度 $\beta=\text{yaw\_degrees}$。Y 坐标不变；X、Z 坐标在 XZ 平面中旋转：

$$
\begin{aligned}
x'' &= \cos\beta\,x'+\sin\beta\,z'\\
y'' &= y'\\
z'' &= -\sin\beta\,x'+\cos\beta\,z'
\end{aligned}
$$

对应代码：

```cpp
return point3(
    yaw_cos * x_after_x + yaw_sin * z_after_x,
    y_after_x,
    -yaw_sin * x_after_x + yaw_cos * z_after_x
);
```

把两次旋转合起来，可以写成矩阵乘法：

$$
\mathbf p_{\text{final}}
=
R_y(\beta)R_x(\alpha)\mathbf p
$$

注意矩阵从右往左作用，所以先绕 X 轴，再绕 Y 轴，和代码顺序一致。若调换顺序，结果通常不同，因为三维旋转不满足交换律：

$$
R_y R_x \ne R_x R_y
$$

## 为什么法线也这样旋转？

法线 `v` 表示表面方向，不是空间位置，所以它不需要平移。但绕轴旋转会让表面方向一起旋转。因此 `direction()` 使用同样的两个旋转公式：

```cpp
vec3 direction(const vec3& v) const
```

后续模型缩放和平移只影响顶点位置；对于这里的**均匀缩放**，旋转后的法线再归一化即可。若使用非均匀缩放，则法线需要用不同的变换方式处理。

要记住的核心区别是：

- `yaw_degrees`：输入的绕 Y 轴角度，单位为度。
- `yaw_angle`：转换为弧度后的角度，因为三角函数需要弧度。
- `yaw_cos`、`yaw_sin`：用于绕 Y 轴旋转公式的 $\cos\beta$、$\sin\beta$。