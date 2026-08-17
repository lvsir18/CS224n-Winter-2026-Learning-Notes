# Lecture 04 — Language Models and Recurrent Neural Networks

> **Stanford CS224N · Winter 2026**  
> 把语言写成条件概率序列，并用 RNN/LSTM 建模历史状态。

**关键词：** `Language Modeling` · `RNN` · `LSTM` · `BPTT` · `Perplexity`  
**课程主线来源：** https://www.dihengye.cn/cs224n/lectures/l04-rnn-and-lm/

> [!NOTE]
> 这份笔记按“概念 → 数学 → 直觉 → 工程意义 → 易错点”组织，中文解释为主，保留关键英文术语。

## 1. Language Modeling
预测下一个 token：

```math
P(x_{t+1}\mid x_{\le t})
```

链式分解：

```math
P(x_{1:T})=
\prod_{t=1}^{T}P(x_t\mid x_{\lt t})
```

训练目标：

```math
\mathcal L=
-\sum_{t=1}^{T}
\log P_\theta(x_t\mid x_{\lt t})
```

## 2. N-gram 的局限
n-gram 近似：

```math
P(x_t\mid x_{\lt t})
\approx
P(x_t\mid x_{t-n+1:t-1})
```

上下文固定、数据稀疏、无法共享相似上下文的统计强度。

## 3. Vanilla RNN
```math
h_t=\tanh(W_hh_{t-1}+W_xx_t+b)
```

```math
P(x_{t+1}\mid x_{\le t})
=
\mathrm{softmax}(W_oh_t)
```

参数在时间步共享，理论上 $h_t$ 可以压缩整个历史。

## 4. Teacher Forcing 与 Exposure Bias
训练输入真实 token：

```math
x_t^{in}=x_t^{gold}
```

推理只能输入模型自己的输出：

```math
x_t^{in}=\hat x_t
```

训练/推理分布不一致形成 exposure bias。

## 5. Perplexity
```math
\mathrm{PPL}
=
\exp\left(
-\frac1T\sum_t\log P(x_t\mid x_{\lt t})
\right)
```

> [!IMPORTANT]
> 不同 tokenizer 下的 PPL 不能直接公平比较。

## 6. BPTT 与梯度消失/爆炸
```math
\frac{\partial h_t}{\partial h_k}
=
\prod_{i=k+1}^{t}
\frac{\partial h_i}{\partial h_{i-1}}
```

矩阵连乘导致远距离梯度指数衰减或增长。

Gradient clipping：

```math
g\leftarrow
g\cdot\min\left(1,\frac{\tau}{\|g\|}\right)
```

## 7. LSTM
```math
f_t=\sigma(W_f[x_t,h_{t-1}]+b_f)
```
```math
i_t=\sigma(W_i[x_t,h_{t-1}]+b_i)
```
```math
\tilde c_t=\tanh(W_c[x_t,h_{t-1}]+b_c)
```
```math
c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t
```
```math
h_t=o_t\odot\tanh(c_t)
```

核心是 cell state 的**加性更新**，给长期梯度提供更平滑路径。

## 8. Seq2Seq
Encoder 把源句编码成状态，Decoder 自回归生成目标句：

```math
P(y_{1:n}\mid x_{1:m})
=
\prod_tP(y_t\mid y_{\lt t},h^{enc})
```

固定长度瓶颈在长句中严重丢信息，这直接引出 Attention。

## Key Takeaways
- 语言模型统一了文本概率、生成与预测。
- RNN 通过隐状态建模历史，但顺序计算和梯度连乘是结构性瓶颈。
- LSTM 用门控与 cell state 缓解长期依赖问题。
- Seq2Seq 的固定向量瓶颈推动了 Attention 的出现。

---

[← Lecture 03](./03-backpropagation-and-neural-networks.md) · [🏠 总目录](../README.md) · [Lecture 05 →](./05-attention-and-transformers.md)
