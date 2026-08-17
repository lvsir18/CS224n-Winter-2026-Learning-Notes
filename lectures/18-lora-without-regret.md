# Lecture 18 — LoRA Without Regret

> **Stanford CS224N · Winter 2026**  
> 从工程与优化视角重新理解 LoRA：低秩更新、显存、rank、merge 与部署。

**关键词：** `LoRA` · `PEFT` · `Low Rank` · `Fine-tuning` · `Deployment`  
**课程主线来源：** https://www.dihengye.cn/cs224n/lectures/l18-lora-without-regret/

> [!NOTE]
> 这份笔记按“概念 → 数学 → 直觉 → 工程意义 → 易错点”组织，中文解释为主，保留关键英文术语。

## 1. LoRA 的数学结构
给定预训练矩阵：

```math
W_0\in\mathbb R^{d\times k}
```

LoRA 只训练低秩更新：

```math
W=W_0+\Delta W
```

```math
\Delta W=
\frac{\alpha}{r}BA
```

其中：

```math
B\in\mathbb R^{d\times r},
\qquad
A\in\mathbb R^{r\times k}
```

## 2. 为什么“Without Regret”？
LoRA 常被当成资源不足时的妥协。更重要的问题是：

> 如果 rank、target modules、学习率与训练预算设计正确，LoRA 能否成为默认 adaptation primitive？

## 3. 训练显存真正花在哪里？
Full FT 除权重外还需要：
- gradients；
- optimizer first moment；
- optimizer second moment；
- 某些设置下的 master weights。

因此节省 trainable parameters 会同时节省多个状态张量。

LoRA 将自由参数从：

```math
dk
```

压缩到：

```math
r(d+k)
```

## 4. 初始化
常见做法：

```math
A\sim\mathcal N(0,\sigma^2),\qquad B=0
```

于是初始：

```math
BA=0
```

模型行为与 base model 完全一致。

## 5. $\alpha/r$ Scaling
```math
\Delta W=
\frac{\alpha}{r}BA
```

这个 scaling 用于控制不同 rank 下的更新幅度，使 rank 与有效步长部分解耦。

## 6. Rank
理论上：

```math
\operatorname{rank}(\Delta W)\le r
```

若最佳任务更新 intrinsic rank 很高，过小 $r$ 会成为瓶颈；反之，过大 $r$ 会增加成本并削弱低秩正则化。

> [!IMPORTANT]
> LoRA 假设的是 **task-specific update 低秩**，不是原始权重本身低秩。

## 7. Target Modules
常见目标：
- $W_Q,W_K,W_V,W_O$；
- FFN gate/up/down projections。

只改 Q/V 参数最省，但任务变化复杂时 all-linear LoRA 往往更有容量。

## 8. Full FT vs LoRA
Full FT：

```math
\Delta W\in\mathbb R^{d\times k}
```

LoRA：

```math
\Delta W=BA
```

后者引入低秩 inductive bias，可能降低过拟合与 forgetting，也可能限制复杂适配。

## 9. Merge
训练后：

```math
W_{\text{merged}}
=
W_0+\frac{\alpha}{r}BA
```

可以直接部署，不需要额外 LoRA 线性层。

也可不 merge，从而共享一个 base model 并动态切换多个 adapter。

## 10. Adapter Composition
简单相加：

```math
W'=W_0+\Delta W_1+\Delta W_2
```

不保证两个能力线性叠加，因为更新子空间可能冲突。因此 adapter merging / routing 本身也是研究问题。

## 11. QLoRA
冻结量化 base：

```math
Q(W_0)
```

训练高精度 LoRA：

```math
h=Q(W_0)x+BAx
```

这进一步降低 base model 显存占用。

## 12. 实践评估
不要只看任务分数，还要看：
- memory；
- train throughput；
- inference throughput；
- adapter storage；
- base capability retention；
- catastrophic forgetting。

## Key Takeaways
- LoRA 是权重更新的低秩参数化。
- 最大显存收益来自 gradients + optimizer states，而不只是 checkpoint。
- rank、target modules、alpha 与 learning rate 必须联合考虑。
- merge 让 LoRA 兼顾训练效率与部署效率。

---

[← Lecture 17](./17-multimodality.md) · [🏠 总目录](../README.md) · [Lecture 19 →](./19-open-questions-in-nlp.md)
