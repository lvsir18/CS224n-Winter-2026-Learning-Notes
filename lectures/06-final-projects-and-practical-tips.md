# Lecture 06 — Final Projects & Practical Tips

> **Stanford CS224N · Winter 2026**  
> 把模型知识转成研究能力：baseline、ablation、error analysis 与可重复实验。

**关键词：** `Research` · `Final Project` · `Ablation` · `Reproducibility`  
**课程主线来源：** https://www.dihengye.cn/cs224n/lectures/l06-final-project/

> [!NOTE]
> 这份笔记按“概念 → 数学 → 直觉 → 工程意义 → 易错点”组织，中文解释为主，保留关键英文术语。

## 学习目标
- 理解 CS224N Final Project 的研究闭环。
- 学会设计 baseline、ablation 与 error analysis。
- 建立可复现实验与工程调试意识。

## 1. Transformer 快速复盘
Decoder-only 的核心是：

```text
Token Embedding
→ Masked Self-Attention
→ Residual + Norm
→ FFN
→ Residual + Norm
→ LM Head
```

Encoder 去掉 causal mask；Encoder-Decoder 再加入 cross-attention。

## 2. 研究项目的正确顺序
```text
Problem
→ Related Work
→ Hypothesis
→ Baseline
→ Method
→ Experiment
→ Ablation
→ Error Analysis
→ Conclusion
```

最危险的做法是“先做一个复杂模型，再寻找它为什么有效”。

## 3. 好的 Research Question
一个研究问题应当：
- 可证伪；
- 可量化；
- 范围可控；
- 有强 baseline；
- 能控制关键变量。

例如，与其问“怎样让模型更聪明”，不如问：

> 固定 7B base model 和 token budget 时，LoRA rank 对 domain adaptation 与 forgetting 的影响是什么？

## 4. Baseline
至少考虑：
1. trivial baseline；
2. standard baseline；
3. strong baseline；
4. ablation baseline。

> [!IMPORTANT]
> 没有强 baseline，“提升”就很难有研究意义。

## 5. Ablation
若完整系统：

```math
M=A+B+C
```

应比较：

```math
M-A,\quad M-B,\quad M-C
```

Ablation 的目标是**机制归因**，不是单纯增加实验数量。

## 6. Error Analysis
平均分会掩盖错误结构。可以建立 taxonomy：
- factual error；
- reasoning error；
- retrieval error；
- format failure；
- long-context failure；
- multilingual failure。

再统计：

```math
P(\text{error type}=k\mid \text{failure})
```

## 7. 数据泄漏
必须严格区分 train / dev / test。若反复根据 test 调参，test 已经变成新的 validation set。

LLM 时代还需关注：
- pretraining contamination；
- benchmark leakage；
- synthetic teacher leakage。

## 8. Reproducibility
至少记录：
- seed；
- checkpoint；
- tokenizer；
- dataset version；
- optimizer / scheduler；
- learning rate；
- batch size；
- max length；
- hardware；
- evaluation script。

## 9. Debugging
优先做 sanity check：
1. 10 个样本能否 overfit？
2. 随机标签是否接近随机性能？
3. loss 是否 finite？
4. mask 是否正确？
5. 梯度是否存在？
6. 关闭新模块后是否恢复 baseline？

## 10. 计算预算
标准 attention：

```math
O(n^2d)
```

sequence length 加倍时，attention score 计算近似变成 4 倍。实验设计前先算预算，避免不可执行的超参数网格。

## Key Takeaways
- 研究项目的核心是完整研究闭环，而不只是实现模型。
- baseline、ablation、error analysis 比“模型更复杂”更重要。
- 先保证实验正确、可复现、无泄漏，再谈性能。

---

[← Lecture 05](./05-attention-and-transformers.md) · [🏠 总目录](../README.md) · [Lecture 07 →](./07-pretraining.md)
