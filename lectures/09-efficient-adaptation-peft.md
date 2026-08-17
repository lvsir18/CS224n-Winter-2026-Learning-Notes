# Lecture 09 — Efficient Adaptation (PEFT)

> **Stanford CS224N · Winter 2026**  
> 冻结大模型，用极少参数完成任务适配：Prompt/Prefix、Adapter 与 LoRA。

**关键词：** `PEFT` · `Prompt Tuning` · `Prefix Tuning` · `Adapter` · `LoRA`  
**课程主线来源：** https://www.dihengye.cn/cs224n/lectures/l09-peft/

> [!NOTE]
> 这份笔记按“概念 → 数学 → 直觉 → 工程意义 → 易错点”组织，中文解释为主，保留关键英文术语。

## 1. 为什么需要 PEFT？
Full fine-tuning 为每个任务保存并更新全部参数，还需存梯度和 optimizer states。百亿级模型上成本极高。

PEFT 的核心假设：任务适配只需要参数空间中的小子空间。

## 2. In-Context Learning vs PEFT
ICL：

```math
P(y\mid \text{examples},x)
```

不更新参数。PEFT 则实际训练少量参数。

## 3. Prompt Tuning
在输入 embedding 前加入连续 soft prompts：

```math
H_0=[p_1,\dots,p_m,E(x_1),\dots,E(x_n)]
```

参数量：

```math
m\cdot d
```

soft prompt 是连续向量，不能当作可读自然语言。

## 4. Prefix Tuning
在每层 attention 的 K/V 中加入可训练前缀：

```math
K'=[K_p;K],\qquad V'=[V_p;V]
```

比只改输入层具有更深层控制能力。

## 5. Adapter
瓶颈模块：

```math
h'=h+W_{\text{up}}\phi(W_{\text{down}}h)
```

其中：

```math
r\ll d
```

优点是模块化；缺点是推理时增加额外顺序计算。

## 6. LoRA
冻结：

```math
W_0
```

只训练：

```math
\Delta W=BA
```

其中：

```math
B\in\mathbb R^{d\times r},\quad
A\in\mathbb R^{r\times k}
```

前向：

```math
h=W_0x+\frac{\alpha}{r}BAx
```

常见初始化 $B=0$，保证一开始 $\Delta W=0$。

## 7. 参数效率
原矩阵参数：

```math
dk
```

LoRA 参数：

```math
r(d+k)
```

例如 $d=k=4096,r=8$：

```math
\frac{dk}{r(d+k)}=256
```

单矩阵可减少约 256 倍可训练参数。

## 8. Merge
部署时：

```math
W_{\text{merged}}
=
W_0+\frac{\alpha}{r}BA
```

所以 LoRA 可以做到 merge 后零额外线性层推理开销。

## 9. Rank 的真正含义
LoRA 假设的是：

```math
\operatorname{rank}(\Delta W)\ll \min(d,k)
```

不是“原始 $W_0$ 低秩”。

rank 太小会限制适配能力；太大则削弱 PEFT 的效率优势。

## 10. 方法对比
| 方法 | 修改位置 | 推理额外开销 |
|---|---|---:|
| Prompt Tuning | 输入 embedding | 占 context |
| Prefix Tuning | 每层 K/V | 有 |
| Adapter | Block 中插模块 | 有 |
| LoRA | 权重增量 | merge 后无 |

## Key Takeaways
- PEFT 是“限制适配自由度”换取训练与存储效率。
- Prompt/Prefix 改 activation/context；LoRA 改 weight-update 子空间。
- LoRA 的核心公式是 $\Delta W=BA$。

---

[← Lecture 08](./08-post-training.md) · [🏠 总目录](../README.md) · [Lecture 10 →](./10-rag-and-language-agents.md)
