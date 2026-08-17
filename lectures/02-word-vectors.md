# Lecture 02 — Word Vectors

> **Stanford CS224N · Winter 2026**  
> 从 one-hot 到分布式语义：掌握 Word2Vec、Negative Sampling 与 GloVe 的数学核心。

**关键词：** `Word2Vec` · `Skip-gram` · `Negative Sampling` · `GloVe`  
**课程主线来源：** https://www.dihengye.cn/cs224n/lectures/l02-word-vectors/

> [!NOTE]
> 这份笔记按“概念 → 数学 → 直觉 → 工程意义 → 易错点”组织，中文解释为主，保留关键英文术语。

## 学习目标
- 理解 Distributional Semantics。
- 推导 Skip-gram softmax 与 Negative Sampling。
- 理解 GloVe 为什么使用全局共现矩阵。
- 区分 intrinsic / extrinsic evaluation。

## 1. 从 one-hot 到 distributed representation
one-hot 向量：

```math
x_w\in\mathbb R^{|V|}
```

任意不同词都正交，因此不能表达 `cat` 与 `dog` 比 `cat` 与 `democracy` 更相似。

分布式语义的核心假设是：**相似上下文中的词具有相似意义。**

## 2. Skip-gram
给定中心词 $c$，预测上下文词 $o$：

```math
P(o\mid c)=
\frac{\exp(u_o^\top v_c)}
{\sum_{w\in V}\exp(u_w^\top v_c)}
```

窗口目标：

```math
J=-\sum_t\sum_{-m\le j\le m,j\ne0}
\log P(w_{t+j}\mid w_t)
```

其梯度直觉是：
- 把中心词向量拉向真实上下文；
- 推离模型当前认为可能但实际错误的词。

## 3. Negative Sampling
Full softmax 每次需要遍历整个词表，代价高。Negative Sampling 改成二分类：

```math
\log\sigma(u_o^\top v_c)+
\sum_{k=1}^{K}
\mathbb E_{w_k\sim P_n}
\log\sigma(-u_{w_k}^\top v_c)
```

常用噪声分布：

```math
P_n(w)\propto f(w)^{3/4}
```

它减少超高频词的统治，同时保留真实频率结构。

## 4. CBOW vs Skip-gram
| 方法 | 输入 | 预测 | 特点 |
|---|---|---|---|
| CBOW | 上下文 | 中心词 | 更快 |
| Skip-gram | 中心词 | 上下文 | 对低频词更友好 |

## 5. GloVe
设 $X_{ij}$ 为词 $i,j$ 的共现次数：

```math
J=\sum_{i,j}f(X_{ij})
\left(
w_i^\top\tilde w_j+b_i+\tilde b_j-\log X_{ij}
\right)^2
```

GloVe 让向量点积拟合 log co-occurrence，把局部 embedding 学习与全局统计结合起来。

## 6. 词类比
经典几何关系：

```math
v_{\text{king}}-v_{\text{man}}+v_{\text{woman}}
\approx v_{\text{queen}}
```

求解常用余弦相似度：

```math
d^*=\arg\max_d
\cos(v_d,v_b-v_a+v_c)
```

> [!WARNING]
> 这反映 embedding 的几何规律，不等价于严格符号逻辑推理。

## 7. 评估
**Intrinsic**：similarity、analogy、nearest neighbor。  
**Extrinsic**：放入 NER、QA、sentiment 等真实任务观察最终性能。

## 8. 静态词向量的局限
同一个 `bank` 只有一个 $v_{\text{bank}}$，无法同时区分“银行”和“河岸”。

后续 contextual representation 改为：

```math
h_t=f_\theta(x_{1:T},t)
```

即同一 token 在不同上下文中拥有不同表示。

## Key Takeaways
- Word2Vec 学到的是上下文预测结构，而不是人工语义标签。
- Negative Sampling 是训练效率的关键。
- GloVe 强调全局共现。
- 静态 embedding 是 Transformer 表示学习的前身，但无法解决上下文多义性。

---

[← Lecture 01](./01-introduction-and-history-of-nlp.md) · [🏠 总目录](../README.md) · [Lecture 03 →](./03-backpropagation-and-neural-networks.md)
