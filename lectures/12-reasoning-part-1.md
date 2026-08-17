# Lecture 12 — Reasoning 1/2

> **Stanford CS224N · Winter 2026**  
> Reasoning 不只来自参数规模，也来自 decoding、CoT、self-consistency 与 RL。

**关键词：** `Reasoning` · `CoT` · `GRPO` · `Decoding` · `Test-Time Compute`  
**课程主线来源：** https://www.dihengye.cn/cs224n/lectures/l12-reasoning-part-1/

> [!NOTE]
> 这份笔记按“概念 → 数学 → 直觉 → 工程意义 → 易错点”组织，中文解释为主，保留关键英文术语。

## 1. Decoding 是模型行为的一部分
模型提供：

```math
P_\theta(x_t\mid x_{\lt t})
```

最终输出取决于如何从该分布搜索或采样。

## 2. Greedy / Beam
Greedy：

```math
x_t=\arg\max_xP(x\mid x_{\lt t})
```

Beam Search 保留 $B$ 个前缀，按累计 log probability 排序。$B=1$ 时就是 greedy。

问题：最高概率序列不一定最自然，beam 可能产生重复与过度保守文本。

## 3. Temperature
```math
P_i(T)=
\frac{\exp(z_i/T)}
{\sum_j\exp(z_j/T)}
```

- $T<1$：更尖锐；
- $T>1$：更随机。

## 4. Top-k 与 Top-p
Top-k 只保留概率最高的 $k$ 个 token。

Top-p 找最小集合 $S$：

```math
\sum_{i\in S}P_i\ge p
```

然后在 $S$ 中重新归一化采样。

## 5. Chain-of-Thought
把：

```math
x\rightarrow y
```

变成：

```math
x\rightarrow z_1\rightarrow z_2\rightarrow\cdots\rightarrow y
```

中间 tokens 相当于 test-time scratchpad，可把复杂问题拆成局部步骤。

## 6. Self-Consistency
采样多条 reasoning path：

```math
z^{(1)},\dots,z^{(K)}
```

对最终答案多数投票：

```math
\hat y=
\arg\max_y
\sum_{k=1}^{K}
\mathbf1[y^{(k)}=y]
```

本质是用更多 test-time compute 降低单轨迹方差。

## 7. Reasoning as Test-Time Scaling
能力可写成：

```math
\text{performance}
=
f(\text{training compute},\text{test compute})
```

推理时可以增加：
- reasoning tokens；
- sampling；
- search；
- verification；
- backtracking。

## 8. 可验证 Reward
数学、代码等任务可定义：

```math
r(x,y)=
\mathbf1[\mathrm{verify}(y)=\text{correct}]
```

这使大规模 reasoning RL 成为可能。开放式写作则难以构造同样可靠的 reward。

## 9. GRPO
对同一问题采样 $G$ 个回答：

```math
y_1,\dots,y_G
```

组内标准化：

```math
A_i=
\frac{r_i-\mu_G}{\sigma_G+\epsilon}
```

无需单独训练 value model，即可让高于组平均的回答获得正优势。

## 10. PPO vs GRPO
| 项目 | PPO | GRPO |
|---|---|---|
| Value model | 需要 | 不需要 |
| Advantage | critic 估计 | group-relative |
| 复杂度 | 高 | 较低 |
| 典型用途 | 通用 RLHF | reasoning RL |

## 11. DAPO 关注什么？
核心是大规模 reasoning RL 中的：
- clipping；
- entropy；
- token-level credit；
- off-policy drift；
- 长回答偏差。

策略太快坍缩会失去探索能力。

## 12. 易错点
> [!WARNING]
> CoT 更长不保证更正确，可能出现 overthinking、循环、错误合理化。

> [!WARNING]
> RL 更像是在强化已有能力和探索策略，而不是从空白模型凭空创造推理。

## Key Takeaways
- Decoding 决定模型分布如何变成实际行为。
- CoT 把额外 token 变成计算资源。
- Self-consistency 是 test-time ensemble。
- 可验证 reward 是 modern reasoning RL 的关键。

---

[← Lecture 11](./11-evaluation.md) · [🏠 总目录](../README.md) · [Lecture 13 →](./13-reasoning-part-2.md)
