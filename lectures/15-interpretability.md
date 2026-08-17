# Lecture 15 — Interpretability

> **Stanford CS224N · Winter 2026**  
> 从“模型做对了”追问“模型为什么这样做”：probe、concept、circuit 与因果解释。

**关键词：** `Interpretability` · `Probing` · `CAV` · `Mechanistic Interpretability`  
**课程主线来源：** https://www.dihengye.cn/cs224n/lectures/l15-interpretability/

> [!NOTE]
> 这份笔记按“概念 → 数学 → 直觉 → 工程意义 → 易错点”组织，中文解释为主，保留关键英文术语。

## 1. Interpretability 的目标
核心问题：
- 模型表示了什么？
- 哪些内部机制导致输出？
- 模型是否真的使用了我们看到的证据？
- 解释能否帮助预测失败？

## 2. 三个层次
1. neuron / feature-level；
2. representation-level；
3. circuit / mechanistic-level。

## 3. Probing
训练简单 probe：

```math
\hat y=\operatorname{softmax}(Wh+b)
```

看属性是否能从 hidden state 中读出。

关键区分：

```math
\text{information present}
\neq
\text{information causally used}
```

## 4. Concept Activation Vector
用 concept examples 与 counterexamples 在 activation space 训练线性方向：

```math
v_C
```

概念强度可近似：

```math
s_C(h)=v_C^\top h
```

这是 concept-level interpretability 的代表思路。

## 5. Linear Representation Hypothesis
很多概念可能近似以线性方向存在，但：
- 可线性读出不等于单一语义轴；
- 不等于它是因果机制；
- 不等于所有 context 都共享同一方向。

## 6. Attention Is Not Explanation
Attention map：

```math
A_{ij}
```

只是中间计算量。要建立因果解释，需要 intervention：
- ablation；
- activation patching；
- causal tracing；
- feature intervention。

## 7. Mechanistic Interpretability
研究：
- attention heads；
- MLP features；
- induction heads；
- copying circuits；
- superposition。

### Superposition
有限维度可用非正交方向表示大量 features，导致 polysemantic neurons。Sparse autoencoder 等方法试图从 dense activation 中恢复更稀疏 feature basis。

## 8. Faithfulness vs Comprehensibility
解释通常存在 Pareto trade-off：

```math
\text{faithfulness}
\leftrightarrow
\text{human comprehensibility}
```

最简单的解释不一定忠实，最忠实的解释也可能过于复杂。

## 9. Agentic Interpretability
让 AI agent 自动：
- 生成机制假设；
- 设计 intervention；
- 运行实验；
- 汇总证据；
- 修正解释。

这使 interpretability 越来越接近自动化科学研究。

## 10. 解释也要评估
可以测：
- predictive power；
- causal fidelity；
- localization；
- robustness；
- human usefulness。

> [!WARNING]
> “可视化看起来合理”不是解释有效的充分证据。

## Key Takeaways
- Interpretability 应从相关性描述走向因果机制。
- Probe 只说明信息可读出。
- Attention weights 不是自动解释。
- Concept-level 与 mechanistic-level 方法互补。

---

[← Lecture 14](./14-tokenization-and-multilinguality.md) · [🏠 总目录](../README.md) · [Lecture 16 →](./16-ai-impact-on-humanity.md)
