# Lecture 08 — Post-training

> **Stanford CS224N · Winter 2026**  
> 把会续写的 base LM 变成会遵循用户意图的 assistant：SFT、RLHF、PPO 与 DPO。

**关键词：** `SFT` · `RLHF` · `PPO` · `DPO` · `Alignment`  
**课程主线来源：** https://www.dihengye.cn/cs224n/lectures/l08-post-training/

> [!NOTE]
> 这份笔记按“概念 → 数学 → 直觉 → 工程意义 → 易错点”组织，中文解释为主，保留关键英文术语。

## 1. 为什么 Base LM 不是 Assistant？
预训练只优化：

```math
\max_\theta\sum_t\log P_\theta(x_t\mid x_{<t})
```

它学习“文本接下来是什么”，而不是“用户希望模型做什么”。Post-training 用行为数据重新塑造模型。

## 2. SFT
数据：

```math
(x,y)=(\text{instruction/context},\text{ideal response})
```

目标：

```math
\mathcal L_{\text{SFT}}
=
-\sum_{t\in \text{response}}
\log\pi_\theta(y_t\mid x,y_{<t})
```

SFT 教会对话格式、任务范式和指令遵循。

## 3. Preference Data
使用：

```math
(x,y_w,y_l)
```

其中 $y_w$ 是 chosen，$y_l$ 是 rejected。相对偏好比单一 reference 更适合开放式生成。

## 4. Reward Model
Bradley-Terry：

```math
P(y_w\succ y_l\mid x)
=
\sigma(r_\phi(x,y_w)-r_\phi(x,y_l))
```

Loss：

```math
\mathcal L_{\text{RM}}
=
-\log\sigma(r_\phi(x,y_w)-r_\phi(x,y_l))
```

## 5. RLHF
典型目标：

```math
\max_\theta
\mathbb E_{y\sim\pi_\theta}[r_\phi(x,y)]
-
\beta D_{\mathrm{KL}}
(\pi_\theta\|\pi_{\text{ref}})
```

reward 提高偏好质量；KL 防止策略远离 base/reference 过多。

## 6. PPO
概率比：

```math
\rho_t=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}
```

clipped objective：

```math
L=
\mathbb E[
\min(
\rho_tA_t,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t
)]
```

核心是限制单次更新幅度。

## 7. DPO
DPO 直接优化偏好对：

```math
\mathcal L_{\text{DPO}}
=
-\log\sigma
\left(
\beta[
\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}
-
\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}
]
\right)
```

不需要显式 reward model + online RL pipeline。

## 8. 对比
| 方法 | 数据 | 作用 |
|---|---|---|
| SFT | ideal response | 学模仿/指令 |
| RLHF | preference | reward + KL 优化 |
| DPO | preference pair | 直接 pairwise 优化 |

## 9. Goodhart 与 Alignment Tax
如果：

```math
r_\phi\neq r^*
```

过度优化 reward model 会利用其漏洞。Post-training 还可能影响：
- calibration；
- diversity；
- raw LM capability；
- unusual knowledge。

## 10. Constitutional AI
显式原则指导：
1. critique + revision + SFT；
2. AI preference + preference optimization。

它减少纯人工偏好标注依赖，但也提出“谁定义价值”的问题。

## Key Takeaways
- Pretraining 学文本分布，post-training 学助手行为。
- SFT 是基础行为塑形，preference optimization 负责相对质量。
- RLHF 与 DPO 都必须面对 reward misspecification / Goodhart。
- Alignment 是多目标折中，不是简单“模型变好”。

---

[← Lecture 07](./07-pretraining.md) · [🏠 总目录](../README.md) · [Lecture 09 →](./09-efficient-adaptation-peft.md)
