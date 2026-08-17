# Lecture 05 — Attention and Transformers

> **Stanford CS224N · Winter 2026**  
> 从递归序列模型转向内容寻址：Self-Attention 与 Transformer 成为现代 LLM 的主架构。

**关键词：** `Attention` · `Transformer` · `QKV` · `Multi-Head Attention`  
**课程主线来源：** https://www.dihengye.cn/cs224n/lectures/l05-transformers/

> [!NOTE]
> 这份笔记按“概念 → 数学 → 直觉 → 工程意义 → 易错点”组织，中文解释为主，保留关键英文术语。

## 1. Attention 的动机
RNN 中信息必须沿时间步逐个传播。Attention 让当前位置直接读取其他位置，显著缩短远距离信息路径。

## 2. Query-Key-Value
输入：

```math
X\in\mathbb R^{n\times d_{\text{model}}}
```

投影：

```math
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
```

- Query：我在找什么？
- Key：我能怎样被匹配？
- Value：真正被读取的内容。

## 3. Scaled Dot-Product Attention
```math
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V
```

相似度矩阵：

```math
S_{ij}=q_i^\top k_j
```

若各维方差约为 1，则点积方差约随 $d_k$ 增长；除以 $\sqrt{d_k}$ 可避免 softmax 过度饱和。

## 4. Causal Mask
自回归 LM 不能看未来：

```math
M_{ij}=
\begin{cases}
0,&j\le i\\
-\infty,&j>i
\end{cases}
```

```math
A=\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}+M
\right)
```

## 5. Multi-Head Attention
```math
\text{head}_i=
\operatorname{Attention}(XW_i^Q,XW_i^K,XW_i^V)
```

```math
\operatorname{MHA}(X)=
\operatorname{Concat}(\text{head}_1,\dots,\text{head}_h)W_O
```

多头允许模型在不同子空间学习不同关系。

## 6. Positional Encoding
Self-attention 本身不携带顺序，因此需要位置表示。经典 sinusoidal：

```math
PE(pos,2i)=
\sin\left(
\frac{pos}{10000^{2i/d}}
\right)
```

```math
PE(pos,2i+1)=
\cos\left(
\frac{pos}{10000^{2i/d}}
\right)
```

## 7. Transformer Block
```text
Attention
→ Residual
→ Norm
→ FFN
→ Residual
→ Norm
```

FFN：

```math
\operatorname{FFN}(x)=W_2\phi(W_1x+b_1)+b_2
```

Attention 负责 token 间通信；FFN 负责单位置通道变换。

## 8. 三类架构
| 架构 | 信息可见性 | 典型模型/任务 |
|---|---|---|
| Encoder-only | 双向 | BERT、分类、抽取 |
| Decoder-only | 因果 | GPT、通用生成 |
| Encoder-Decoder | 双向 encoder + causal decoder | T5、翻译、摘要 |

## 9. 复杂度
标准 attention：

```math
O(n^2d)
```

当序列增长时，$n^2$ 是长上下文主要瓶颈之一。

## 10. 为什么 Transformer 赢？
- 任意位置通信路径短；
- 训练时 token 位置并行；
- residual + norm 易扩展；
- 与大规模数据/计算高度匹配。

> [!WARNING]
> Attention weight 并不自动等于“解释”。它只是中间计算量。

## Key Takeaways
- Attention 本质是可微的内容寻址/软检索。
- $\sqrt{d_k}$ 是数值稳定性设计。
- mask 决定模型能看哪些位置。
- Transformer 是 Attention、FFN、Residual、Norm、Position 的组合系统。

---

[← Lecture 04](./04-language-models-and-rnns.md) · [🏠 总目录](../README.md) · [Lecture 06 →](./06-final-projects-and-practical-tips.md)
