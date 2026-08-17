# Lecture 19 — Open Questions in NLP

> **Stanford CS224N · Winter 2026**  
> 课程收官：当暴力 scaling 面临瓶颈，NLP 的下一步是数据、推理、系统与新评估。

**关键词：** `Open Questions` · `Smart Scaling` · `Reasoning` · `Agents` · `Future NLP`  
**课程主线来源：** https://www.dihengye.cn/cs224n/lectures/l19-open-questions/

> [!NOTE]
> 这份笔记按“概念 → 数学 → 直觉 → 工程意义 → 易错点”组织，中文解释为主，保留关键英文术语。

## 1. Brute-Force Scaling 的边界
过去常见经验：

```math
\text{more data}+
\text{more parameters}+
\text{more compute}
\Rightarrow
\text{better model}
```

但高质量自然数据、硬件、能源与训练预算都有限。问题转向：**下一阶段应该扩展什么？**

## 2. 数据瓶颈
互联网文本不是无限的，继续扩大 crawl 会遇到：
- duplication；
- low-quality data；
- synthetic contamination；
- privacy/copyright；
- language imbalance。

因此关注点从 data quantity 转向：

```math
\text{quality}+
\text{diversity}+
\text{curriculum}
```

## 3. Synthetic Data
模型生成训练样本：

```math
x_{\text{syn}}\sim q_\phi(x)
```

优势：
- 定向补充稀缺任务；
- 生成 reasoning traces；
- 可用 verifier 自动筛选。

风险：
- mode collapse；
- teacher bias amplification；
- feedback loop；
- diversity loss。

## 4. Smart Data Selection
理想目标是优先训练高 information gain 样本：

```math
x^*=
\arg\max_x \Delta\mathcal I(\theta;x)
```

实际可通过 uncertainty、gradient diversity、novelty、difficulty 等近似。

## 5. Test-Time Reasoning
当预训练数据增长放缓，可以把更多计算放到 inference：

```text
generate
→ verify
→ search
→ revise
→ answer
```

这把 scaling 从参数规模扩展到动态 test-time computation。

## 6. Verifiable Rewards
数学、代码等任务可以：

```math
r(y)=\mathbf1[\operatorname{verify}(y)]
```

这使 synthetic reasoning data + RL 形成自动闭环。

开放问题是：开放式语言任务如何获得同样可靠、低偏差、可扩展的 reward？

## 7. Transformer 之后？
标准 attention：

```math
O(n^2)
```

推动：
- sparse attention；
- recurrent memory；
- state-space model；
- hybrid architecture；
- retrieval memory；
- adaptive depth。

真正核心问题不是“谁取代 Transformer”，而是：

> 信息应存于参数、context、external memory 还是 recurrent state？

## 8. Agentic Systems
未来研究单位可能从单一 model 变成 system：

```text
planner
+ retriever
+ tools
+ memory
+ verifier
+ model
+ safety layer
```

这要求新的长程任务评估，而不是只测单轮 QA。

## 9. Long-Horizon Credit Assignment
Agent 可能数十步后才得到最终 reward。如何把 reward 归因到早期动作，是：

```math
\text{credit assignment}
```

Outcome reward 方差大；process reward 又可能限制探索。

## 10. Epistemic Uncertainty
理想系统应区分：
- knows；
- does not know；
- conflicting evidence；
- cannot verify。

不仅输出 $y$，还应有可靠的：

```math
P(\text{answer correct}\mid x)
```

## 11. Diversity vs Optimization
若只优化：

```math
\max \mathbb E[r(y)]
```

可能压低：

```math
H(P(y\mid x))
```

即输出多样性。如何同时提高平均质量并保护文化、认知与表达多样性，是重要开放问题。

## 12. Multilingual & Low-Resource NLP
仍然存在：
- tokenizer unfairness；
- low-resource data；
- cultural benchmark scarcity；
- alignment mismatch；
- dialect robustness。

## 13. Efficiency as a First-Class Objective
真实 utility 更像：

```math
U=f(\text{quality},\text{latency},\text{memory},\text{energy},\text{cost})
```

未来模型不应只追求 accuracy。

## 14. 课程总闭环
```mermaid
flowchart LR
A[Word Vectors] --> B[Neural Nets]
B --> C[RNN / LM]
C --> D[Transformer]
D --> E[Pretraining]
E --> F[Post-training]
F --> G[PEFT]
G --> H[RAG / Agents]
H --> I[Evaluation]
I --> J[Reasoning]
J --> K[Multilingual / Interpretability / Multimodal]
K --> L[Open Problems]
```

## 15. 最值得继续追踪的问题
1. 如何用更少数据学到更强表示？
2. 如何设计抗 Goodhart 的 reward？
3. 如何自适应分配 test-time compute？
4. 如何让 Agent 在长期任务中可靠、安全、可恢复？
5. 如何让模型知道自己不知道？
6. 如何在提高质量时保留多样性？
7. 如何实现真正公平的 multilingual modeling？
8. Interpretability 如何走向因果机制？
9. 如何重新设计 memory 与 computation？
10. 如何统一 capability、safety、reliability 与 efficiency 评估？

## Key Takeaways
- Scaling 没有结束，但 scaling 的对象正在变化。
- 数据质量、synthetic data、reasoning、verification、memory 与 agents 都是新扩展轴。
- NLP 的研究对象正在从单模型升级为复杂智能系统。

---

[← Lecture 18](./18-lora-without-regret.md) · [🏠 总目录](../README.md) · [README →](../README.md)
