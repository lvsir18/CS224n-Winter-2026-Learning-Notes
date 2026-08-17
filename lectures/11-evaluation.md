# Lecture 11 — Evaluation

> **Stanford CS224N · Winter 2026**  
> 模型能力越来越强后，最难的问题之一变成：我们究竟应该如何测它？

**关键词：** `Evaluation` · `Benchmarking` · `LLM-as-a-Judge` · `Calibration`  
**课程主线来源：** https://www.dihengye.cn/cs224n/lectures/l11-evaluation/

> [!NOTE]
> 这份笔记按“概念 → 数学 → 直觉 → 工程意义 → 易错点”组织，中文解释为主，保留关键英文术语。

## 1. 为什么 Evaluation 越来越难？
Benchmark 的生命周期越来越短：

```text
设计 → 发布 → 被追赶 → 饱和 → 新 Benchmark
```

单一 benchmark 容易受到数据污染、prompt 过拟合、annotation artifact 与题型模式影响。

## 2. 评估必须是多维的
至少区分：
- **Capability**：能不能做；
- **Reliability**：是否稳定、校准；
- **Safety**：是否有风险；
- **Efficiency**：延迟、吞吐、成本；
- **Usefulness**：真实用户是否受益。

## 3. Accuracy / Exact Match
```math
\operatorname{Acc}
=
\frac1N\sum_{i=1}^{N}
\mathbf1[\hat y_i=y_i]
```

适合有唯一答案的任务，但无法衡量开放式回答质量。

## 4. Precision / Recall / F1
```math
P=\frac{TP}{TP+FP},\qquad
R=\frac{TP}{TP+FN}
```

```math
F_1=\frac{2PR}{P+R}
```

适合抽取、分类、检索等任务。

## 5. BLEU / ROUGE
BLEU 更强调 n-gram precision，ROUGE 常强调 recall。它们的根本局限是：

> 词面重合 ≠ 语义正确。

开放问答、长文本写作和对话中，单纯 overlap 指标非常有限。

## 6. Benchmark Contamination
需要区分：
- exact contamination；
- paraphrase contamination；
- benchmark-derived training data；
- solution contamination。

高分可能来自记忆而非泛化。

## 7. Annotation Artifacts
若标签与某些表面 pattern 偶然相关，模型可能学习：

```math
P(y\mid \text{artifact})
```

而不是我们想测的能力。

## 8. LLM-as-a-Judge
Judge：

```math
J(x,y_a,y_b)\rightarrow\{a,b,tie\}
```

优势是可扩展、适合开放文本；风险包括：
- position bias；
- verbosity bias；
- self-preference；
- style bias；
- judge version drift。

可靠做法包括交换答案顺序、多 judge、human calibration、显式 rubric。

## 9. Human Evaluation
必须明确：
- 标注说明；
- pairwise vs absolute rating；
- 标注者背景；
- 是否可查资料；
- agreement；
- quality control。

开放任务通常 pairwise preference 比 1–10 打分稳定。

## 10. Calibration
理想状态：

```math
P(\text{correct}\mid \text{confidence}=p)\approx p
```

高 accuracy 但极度过度自信的模型，在高风险领域仍然不可靠。

## 11. Goodhart's Law
当 metric 变成优化目标，系统会越来越擅长利用 metric 漏洞。

可以抽象：

```math
m=g(c)+\epsilon
```

持续最大化 $m$ 可能利用噪声项 $\epsilon$，而不真正提升 latent capability $c$。

## 12. Evaluation Protocol
报告模型时至少公开：
- model/checkpoint；
- tokenizer；
- prompt；
- few-shot examples；
- decoding；
- seed；
- judge；
- metric implementation；
- latency/cost。

## Key Takeaways
- Evaluation 本身就是建模问题。
- Benchmark 饱和、污染、artifact 都会让高分失真。
- 开放生成应结合自动指标、LLM judge 与 human evaluation。
- 真正的模型质量是多维向量，不是单个 leaderboard number。

---

[← Lecture 10](./10-rag-and-language-agents.md) · [🏠 总目录](../README.md) · [Lecture 12 →](./12-reasoning-part-1.md)
