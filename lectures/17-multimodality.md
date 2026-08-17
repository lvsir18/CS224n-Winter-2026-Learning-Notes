# Lecture 17 — Multimodality

> **Stanford CS224N · Winter 2026**  
> 统一文本、图像等模态：理解跨模态表示、融合架构与混合生成目标。

**关键词：** `Multimodality` · `VLM` · `Transfusion` · `Grounding`  
**课程主线来源：** https://www.dihengye.cn/cs224n/lectures/l17-multimodality/

> [!NOTE]
> 这份笔记按“概念 → 数学 → 直觉 → 工程意义 → 易错点”组织，中文解释为主，保留关键英文术语。

## 1. Multimodal Foundation Model
目标是统一处理：
- text；
- image；
- audio；
- video；
- 其他连续或离散信号。

困难在于不同模态的数据结构与生成分布不相同。

## 2. 两条基本路线
### Modular / Dual Encoder
不同模态独立编码，在共享空间对齐：

```math
s(i,t)=
\frac{f_I(i)^\top f_T(t)}
{\|f_I(i)\|\|f_T(t)\|}
```

适合 retrieval / matching。

### Unified Generative Model
把不同模态映射到同一 Transformer 表示空间，进行更深 cross-modal interaction。

## 3. 图像如何进入 Transformer？
典型流程：
1. 图像切成 patch；
2. patch projection；
3. 得到视觉 token；
4. 与文本 token 联合建模或 cross-attention。

若图像大小 $H\times W$，patch 大小 $P\times P$：

```math
N=\frac{HW}{P^2}
```

视觉 token 数直接影响 context 和 attention 成本。

## 4. Discrete vs Continuous Generation
文本天然是离散 token：

```math
x_t\sim P(x_t\mid x_{<t})
```

图像可以：
- 离散化成 image tokens 做 autoregressive generation；
- 在连续 latent space 做 diffusion。

## 5. Transfusion 式混合目标
课程材料强调把两种目标放入同一 Transformer：

```math
\mathcal L
=
\mathcal L_{\text{LM}}
+
\lambda\mathcal L_{\text{diffusion}}
```

文本：

```math
\mathcal L_{\text{LM}}
=
-\sum_t\log P(x_t\mid x_{<t})
```

图像 latent：

```math
\mathcal L_{\text{diff}}
=
\mathbb E_{t,\epsilon}
\left[
\|\epsilon-\epsilon_\theta(z_t,t,c)\|^2
\right]
```

关键点是：**统一 backbone 不意味着所有模态必须共享同一种输出分布。**

## 6. Mixture-of-Transformers 思路
共享 attention 负责跨模态通信，模态专属 FFN 处理特有特征：

```math
h'=
\operatorname{Attn}(h)+
\operatorname{FFN}_{m}(h)
```

这种设计在“共享”与“专门化”之间折中。

## 7. Early Fusion vs Late Fusion
| 方式 | 特点 | 优势 | 风险 |
|---|---|---|---|
| Early Fusion | 早期混合 token | 交互充分 | 成本高、统计差异大 |
| Late Fusion | 先独立编码 | 模块化 | 底层交互较弱 |

## 8. Grounding
图文 pair 只提供弱监督。真正 grounding 要回答：
- 某个词对应图中哪个区域？
- 生成事实是否有视觉证据？
- 模型是真的看图，还是靠语言先验猜？

## 9. Multimodal Hallucination
VLM 可能描述图中不存在的对象，原因包括：
- language prior 过强；
- vision encoder 丢信息；
- fusion 不充分；
- caption data 偏差。

因此要区分：

```math
\text{linguistic plausibility}
\quad\text{vs}\quad
\text{visual faithfulness}
```

## 10. 多模态评估
至少考虑：
- recognition；
- OCR；
- spatial reasoning；
- visual QA；
- grounding；
- hallucination；
- cross-modal generation。

单一 caption score 不能代表完整多模态能力。

## Key Takeaways
- Multimodality 的难点是统一不同模态的表示、损失与交互。
- 视觉 token 数量决定了显著的计算成本。
- Unified Transformer 可以搭配 modality-specific objective。
- 真正的 VLM 能力要求 grounding，而不是只学图文共现。

---

[← Lecture 16](./16-ai-impact-on-humanity.md) · [🏠 总目录](../README.md) · [Lecture 18 →](./18-lora-without-regret.md)
