# Lecture 07 — Pretraining

> **Stanford CS224N · Winter 2026**  
> 在海量无标注数据上学习可迁移能力：理解 CLM、MLM、T5 与 scaling。

**关键词：** `Pretraining` · `BERT` · `GPT` · `T5` · `Scaling Laws`  
**课程主线来源：** https://www.dihengye.cn/cs224n/lectures/l07-pretraining/

> [!NOTE]
> 这份笔记按“概念 → 数学 → 直觉 → 工程意义 → 易错点”组织，中文解释为主，保留关键英文术语。

## 1. Pretraining 的动机
监督数据昂贵，而自然文本规模巨大。预训练范式：

```text
Large unlabeled corpus
→ self-supervised objective
→ pretrained parameters
→ downstream adaptation
```

它让模型先学习语言统计规律，再用较少标注完成任务。

## 2. Causal Language Modeling
GPT 类目标：

```math
\mathcal L_{\text{CLM}}
=
-\sum_t\log P(x_t\mid x_{<t})
```

优点是训练与生成形式一致，天然适合自回归生成。

## 3. Masked Language Modeling
BERT 类随机遮盖 token：

```math
\mathcal L_{\text{MLM}}
=
-\sum_{t\in M}
\log P(x_t\mid x_{\setminus M})
```

每个被预测位置可以利用左右双向上下文，因此擅长表示学习。

## 4. Denoising / Span Corruption
T5 类把连续 span 替换成 sentinel token，再由 decoder 生成缺失内容。

| 架构 | 目标 | 代表 |
|---|---|---|
| Encoder-only | MLM | BERT |
| Decoder-only | CLM | GPT |
| Encoder-Decoder | Denoising | T5 |

> [!IMPORTANT]
> 架构与预训练目标是耦合的，不能只说“它们都是 Transformer”。

## 5. Fine-tuning
给预训练起点 $\theta_0$：

```math
\theta^*
=
\arg\min_\theta
\sum_{(x,y)\in D}
\mathcal L_{\text{task}}(x,y;\theta)
```

预训练使优化从更好的参数区域出发，因此通常具有更高样本效率。

## 6. In-Context Learning
ICL 不更新参数：

```math
P(y\mid x_1,y_1,\dots,x_k,y_k,x)
```

差别：

| 方法 | 参数变化 | 任务信息存放 |
|---|---|---|
| Fine-tuning | 是 | 权重 |
| ICL | 否 | Context |

## 7. Scaling Laws
经验上 loss 与参数量、数据量呈近似幂律：

```math
L(N)\approx L_\infty+aN^{-\alpha}
```

```math
L(D)\approx L_\infty+bD^{-\beta}
```

真正的问题是 **compute-optimal scaling**：参数、数据和训练计算必须匹配，而不是单独把模型做大。

## 8. 数据质量
现代预训练数据管线通常：

```text
crawl
→ language ID
→ quality filtering
→ deduplication
→ safety/privacy filtering
→ mixture weighting
→ tokenization
```

数据决定知识覆盖、语言分布、偏见、风格和 contamination。

## 9. Probing
简单 probe：

```math
\hat y=\operatorname{softmax}(Wh+b)
```

可用于测试 hidden state 中是否能线性读出某属性。

> [!WARNING]
> “可读出”不等于“模型在实际决策中因果使用了该信息”。

## Key Takeaways
- Pretraining 把 NLP 从 task-specific learning 推向 foundation models。
- CLM、MLM、denoising 对应不同架构和信息可见性。
- Scaling laws 解释了为什么扩大模型/数据/计算长期有效。
- 数据质量与 mixture 是能力上限的重要决定因素。

---

[← Lecture 06](./06-final-projects-and-practical-tips.md) · [🏠 总目录](../README.md) · [Lecture 08 →](./08-post-training.md)
