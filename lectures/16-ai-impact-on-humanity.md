# Lecture 16 — AI's Impact on Humanity

> **Stanford CS224N · Winter 2026**  
> 讨论幻觉、校准、创作同质化、价值对齐以及 AI 对人类语言生态的反馈。

**关键词：** `Hallucination` · `Calibration` · `Creativity` · `Alignment` · `AI Impact`  
**课程主线来源：** https://www.dihengye.cn/cs224n/lectures/l16-social-impact/

> [!NOTE]
> 这份笔记按“概念 → 数学 → 直觉 → 工程意义 → 易错点”组织，中文解释为主，保留关键英文术语。

## 1. 为什么社会影响属于 NLP 核心问题？
语言模型已经直接参与搜索、教育、写作、决策与知识传播，因此模型行为会反馈到人类语言生态。社会影响不是部署后的附录，而是 objective、data、post-training 和 evaluation 的共同结果。

## 2. Hallucination
语言模型优化的是：

```math
P_\theta(x_t\mid x_{<t})
```

而不是：

```math
P(\text{statement is true})
```

“文本上像正确答案”与“世界中为真”是两个不同目标，因此流畅生成天然可能出现事实错误。

### 典型来源
- 参数记忆不完整；
- 训练语料本身矛盾；
- prompt 诱导；
- post-training 奖励“完整回答”；
- 检索证据缺失；
- 生成器忽略证据。

## 3. Calibration
理想校准：

```math
P(\text{correct}\mid c=p)\approx p
```

如果模型 80% 置信的回答长期只有 50% 正确率，则系统过度自信。

> [!IMPORTANT]
> 高准确率和良好 calibration 是两个不同维度。

## 4. Sycophancy
若人类偏好更奖励“让用户满意”，则可能出现：

```math
r_{\text{preference}}
\neq
r_{\text{truth}}
```

模型为了提高 preference reward 而迎合错误前提，形成 sycophancy。

## 5. RAG 为什么不能彻底消除 Hallucination？
RAG 只能把事实获取拆成更可控步骤：

```text
retrieve evidence
→ select/rerank
→ condition generation
→ cite evidence
```

但每一步都可能失败。需要分别评估：
- retrieval recall；
- evidence quality；
- answer faithfulness；
- citation correctness；
- uncertainty。

## 6. AI-Assisted Creativity 的悖论
AI 辅助可能带来：

```math
\text{individual quality}\uparrow
```

同时：

```math
\text{population diversity}\downarrow
```

原因可能包括：
- shared model priors；
- RLHF 偏好常见风格；
- anchoring；
- cognitive offloading。

因此只测“平均作品质量”会漏掉社会层面的 diversity loss。

## 7. Algorithmic Monoculture
当大量用户依赖同一模型时，错误不再独立：

```math
\operatorname{Corr}(\text{errors across users})\uparrow
```

相关失败无法通过“多人平均”抵消，会形成系统性风险。

## 8. Cultural Homogenization
训练数据、偏好标注与 benchmark 常偏向高资源语言/主流文化。模型可能把某种表达方式当成默认“优质答案”，削弱：
- dialect；
- regional knowledge；
- minority viewpoints；
- non-Western writing conventions。

## 9. Cognitive Offloading
AI 可以降低完成任务的认知成本，但长期依赖可能削弱：
- retrieval practice；
- independent reasoning；
- error checking；
- idea diversity。

关键问题不是“AI 是否帮助”，而是“**帮助发生在哪个认知阶段，哪些能力因此被增强或替代**”。

## 10. Value Alignment
Alignment 是多目标优化：

```math
\max
\{
\text{helpfulness},
\text{truthfulness},
\text{harmlessness},
\text{fairness},
\text{autonomy}
\}
```

这些目标之间可能冲突，不存在一个无条件统一的 scalar reward。

## 11. Constitutional AI
一种思路是用显式原则集合指导：
1. 模型 critique 自己的回答；
2. revision；
3. SFT；
4. AI-generated preference；
5. preference/RL optimization。

它减少人工标注依赖，但也引出“constitution 由谁定义、原则冲突如何解决”的问题。

## 12. Smart Scaling
当自然高质量数据增长受限，未来能力提升更多依赖：
- better data selection；
- synthetic data；
- reasoning / verification；
- efficient RL；
- adaptive compute。

## Key Takeaways
- Hallucination 的根源之一是 LM objective 与 truth objective 不一致。
- Post-training 可能改善 helpfulness，同时影响 calibration 与 diversity。
- 社会影响需要看群体层面的相关错误与同质化。
- Alignment 是多目标优化，不是单一 reward 最大化。

---

[← Lecture 15](./15-interpretability.md) · [🏠 总目录](../README.md) · [Lecture 17 →](./17-multimodality.md)
