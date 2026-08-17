# Lecture 13 — Reasoning 2/2

> **Stanford CS224N · Winter 2026**  
> 继续推理主题：用 speculative decoding 与 adaptive compute 解决自回归推理的效率瓶颈。

**关键词：** `Speculative Decoding` · `Inference` · `Off-policy` · `Verification`  
**课程主线来源：** https://www.dihengye.cn/cs224n/lectures/l13-reasoning-part-2/

> [!NOTE]
> 这份笔记按“概念 → 数学 → 直觉 → 工程意义 → 易错点”组织，中文解释为主，保留关键英文术语。

## 1. 为什么自回归生成慢？
标准 Decoder：

```math
x_t\rightarrow x_{t+1}\rightarrow x_{t+2}
```

token 维度串行。大模型每生成一个 token 都要读取大量权重，常受 memory bandwidth 限制。

## 2. Speculative Decoding
小 draft model $p$ 先生成 $K$ 个候选，大 target model $q$ 一次性验证。

```text
Draft:  t1 t2 t3 t4
          ↓ batch verify
Target: ✓  ✓  ✓  ✗
```

接受概率：

```math
\alpha(x)=
\min\left(1,\frac{q(x)}{p(x)}\right)
```

若拒绝，则从修正分布重采样。

> [!IMPORTANT]
> 正确实现的 speculative decoding 保持 target model 原始采样分布，因此属于 lossless acceleration。

## 3. 为什么能加速？
target model 一次 forward 可以并行评估多个 draft positions。若平均每次接受 $a$ 个 token，就把“一次大模型调用生成 1 token”变成“一次调用批准多个 token”。

## 4. Acceptance Rate
```math
A=
\frac{\text{accepted draft tokens}}
{\text{proposed draft tokens}}
```

draft 太弱：$A$ 低。  
draft 太强：自身推理成本高。

因此需要在 draft cost 与 distribution match 之间折中。

## 5. Dynamic Speculation
固定 lookahead $K$ 不一定最优。简单位置可多 draft，困难位置应减少候选长度。

未来方向是根据置信度、历史 acceptance 或 entropy 动态分配 draft budget。

## 6. Universal Speculation
传统方法常要求 draft/target tokenizer 相同。Universal 方法通过 re-encoding/alignment 支持不同 tokenizer，从而允许使用更多轻量 draft model。

## 7. Off-policy Drift
RL 数据可能来自旧策略：

```math
\pi_{\text{old}}
```

当前更新策略是：

```math
\pi_\theta
```

Importance ratio：

```math
\rho=
\frac{\pi_\theta(a\mid s)}
{\pi_{\text{old}}(a\mid s)}
```

两者差异太大时，ratio 方差会爆炸。

## 8. PPO Clipping
```math
\rho^{clip}
=
\operatorname{clip}(\rho,1-\epsilon,1+\epsilon)
```

其目的不是“让训练更保守”这么简单，而是防止少数高 ratio 样本支配梯度。

## 9. Adaptive Test-Time Compute
真正的推理系统不应让所有 query 都消耗相同预算：

```text
easy → short reasoning
hard → long reasoning + search + verification
```

目标常不是最大化 accuracy，而是：

```math
\max
\frac{\text{quality gain}}{\text{extra compute}}
```

## 10. Generator + Verifier
```math
\text{generator}
\rightarrow
\{y_1,\dots,y_K\}
\rightarrow
\text{verifier}
\rightarrow
y^*
```

Verifier 可以是 unit test、symbolic checker、reward model 或另一个 LM。

## Key Takeaways
- 自回归串行性是 LLM latency 的结构性瓶颈。
- Speculative decoding = 小模型提案 + 大模型批量审核。
- acceptance rate 是效率核心变量。
- Reasoning 系统必须共同优化质量、稳定性和推理成本。

---

[← Lecture 12](./12-reasoning-part-1.md) · [🏠 总目录](../README.md) · [Lecture 14 →](./14-tokenization-and-multilinguality.md)
