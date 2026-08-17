# Lecture 03 — Backpropagation and Neural Networks

> **Stanford CS224N · Winter 2026**  
> 用计算图与链式法则训练神经网络：Backpropagation 是后续所有深度 NLP 的底层机制。

**关键词：** `Backpropagation` · `Neural Networks` · `Cross Entropy` · `Autograd`  
**课程主线来源：** https://www.dihengye.cn/cs224n/lectures/l03-neural-nets/

> [!NOTE]
> 这份笔记按“概念 → 数学 → 直觉 → 工程意义 → 易错点”组织，中文解释为主，保留关键英文术语。

## 1. 前向传播
两层网络：

```math
z_1=W_1x+b_1,\quad
h=\phi(z_1),\quad
z_2=W_2h+b_2
```

```math
\hat y=\operatorname{softmax}(z_2),\qquad
\mathcal L=-\log \hat y_y
```

计算图把复杂函数拆成局部可微操作。

## 2. 链式法则与反向传播
若 $y=f(x),z=g(y)$：

```math
\frac{\partial z}{\partial x}
=
\frac{\partial z}{\partial y}
\frac{\partial y}{\partial x}
```

实际框架不会显式构造巨大 Jacobian，而是高效计算 vector-Jacobian product。

## 3. 线性层梯度
若：

```math
z=Wx+b
```

上游梯度 $\delta_z=\partial\mathcal L/\partial z$，则：

```math
\frac{\partial\mathcal L}{\partial W}=\delta_zx^\top
```

```math
\frac{\partial\mathcal L}{\partial b}=\delta_z
```

```math
\frac{\partial\mathcal L}{\partial x}=W^\top\delta_z
```

## 4. 激活函数
Sigmoid：

```math
\sigma'(x)=\sigma(x)(1-\sigma(x))
```

tanh：

```math
\tanh'(x)=1-\tanh^2(x)
```

ReLU：

```math
\operatorname{ReLU}(x)=\max(0,x)
```

现代 Transformer 常用 GELU。关键不是记名字，而是理解激活函数决定非线性与梯度传播性质。

## 5. Softmax + Cross Entropy
```math
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}
```

```math
\mathcal L=-\sum_i y_i\log p_i
```

非常重要的结果：

```math
\boxed{\frac{\partial\mathcal L}{\partial z}=p-y}
```

即“预测分布减真实分布”。

## 6. Window-based Neural Classifier
固定窗口 embedding 拼接：

```math
x=[e_{t-k};\dots;e_t;\dots;e_{t+k}]
```

然后：

```math
h=\tanh(Wx+b)
```

用于 NER 等任务。它比手工特征强，但窗口固定，无法自然建模任意长上下文，因此会引出 RNN。

## 7. Gradient Check
有限差分：

```math
\frac{\partial f}{\partial\theta_i}
\approx
\frac{f(\theta_i+\epsilon)-f(\theta_i-\epsilon)}{2\epsilon}
```

只适合小模型调试。

## 8. Debug Checklist
1. 能否在极小数据集 overfit？
2. loss 是否 finite？
3. gradient norm 是否合理？
4. 参数是否真的更新？
5. mask / padding 是否正确？
6. train/eval mode 是否正确？

## Key Takeaways
- Backprop = 计算图上的链式法则。
- 反向模式自动微分让深层网络训练成为可能。
- Softmax + CE 的核心梯度是 $p-y$。
- 固定窗口模型的局限推动 NLP 转向序列建模。

---

[← Lecture 02](./02-word-vectors.md) · [🏠 总目录](../README.md) · [Lecture 04 →](./04-language-models-and-rnns.md)
