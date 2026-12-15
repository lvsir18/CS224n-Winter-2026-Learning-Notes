<p align="center">
  <a href="https://www.tencentcloud.com/act/pro/cps?intl_cps_key=2f4a8cf72cac09dbb3628515d50f836e" target="_blank" rel="sponsored noopener noreferrer">
    <img src="https://lvsir18.github.io/assets/img/tencent-cloud-promo.svg?v=2" width="100%" alt="腾讯云国际站限时特惠：Lighthouse、CVM 云服务器、云数据库低至 $1.68/月起（推广）">
  </a>
</p>
<p align="center"><sub>推广</sub> · <strong><a href="https://www.tencentcloud.com/act/pro/cps?intl_cps_key=2f4a8cf72cac09dbb3628515d50f836e" target="_blank" rel="sponsored noopener noreferrer">腾讯云国际站热门云产品限时特惠，低至 $1.68/月起 →</a></strong></p>

# 🎓 Stanford CS224N — Natural Language Processing with Deep Learning

> **Winter 2026 · Complete 19-Lecture Notes**
>
> 中文系统讲解 · 保留英文术语 · 数学公式 · 模型直觉 · 工程视角 · GitHub 友好排版

这是一套围绕 **Stanford CS224N: Natural Language Processing with Deep Learning** 整理的系统课程笔记。仓库以课程 19 节 Lecture 为主线，从 **Word Vectors、RNN、Attention、Transformer** 一路延伸到 **Pretraining、Post-training、PEFT、RAG、Agents、Reasoning、Multilinguality、Interpretability 与 Multimodality**。

> [!NOTE]
> 本仓库的目标不是把课件逐页翻译，而是把每节课重新组织为一套可复习、可推导、可建立跨章节联系的 NLP / LLM 知识体系。

---

## 🧭 Course Knowledge Map

```mermaid
flowchart LR
    A[Language & NLP] --> B[Word Vectors]
    B --> C[Neural Networks]
    C --> D[RNN / Language Models]
    D --> E[Attention]
    E --> F[Transformer]
    F --> G[Pretraining]
    G --> H[Post-training]
    H --> I[PEFT / LoRA]
    I --> J[RAG / Agents]
    J --> K[Evaluation]
    K --> L[Reasoning]
    L --> M[Multilinguality]
    M --> N[Interpretability]
    N --> O[Multimodality]
    O --> P[Open Questions]
```

---

## 📚 Lecture Notes

| Lecture | Topic | Notes |
|---:|---|---|
| 01 | **Introduction and the History of NLP** | [📖 阅读笔记](./lectures/01-introduction-and-history-of-nlp.md) |
| 02 | **Word Vectors** | [📖 阅读笔记](./lectures/02-word-vectors.md) |
| 03 | **Backpropagation and Neural Networks** | [📖 阅读笔记](./lectures/03-backpropagation-and-neural-networks.md) |
| 04 | **Language Models and Recurrent Neural Networks** | [📖 阅读笔记](./lectures/04-language-models-and-rnns.md) |
| 05 | **Attention and Transformers** | [📖 阅读笔记](./lectures/05-attention-and-transformers.md) |
| 06 | **Final Projects & Practical Tips** | [📖 阅读笔记](./lectures/06-final-projects-and-practical-tips.md) |
| 07 | **Pretraining** | [📖 阅读笔记](./lectures/07-pretraining.md) |
| 08 | **Post-training** | [📖 阅读笔记](./lectures/08-post-training.md) |
| 09 | **Efficient Adaptation (PEFT)** | [📖 阅读笔记](./lectures/09-efficient-adaptation-peft.md) |
| 10 | **RAG and Language Agents** | [📖 阅读笔记](./lectures/10-rag-and-language-agents.md) |
| 11 | **Evaluation** | [📖 阅读笔记](./lectures/11-evaluation.md) |
| 12 | **Reasoning 1/2** | [📖 阅读笔记](./lectures/12-reasoning-part-1.md) |
| 13 | **Reasoning 2/2** | [📖 阅读笔记](./lectures/13-reasoning-part-2.md) |
| 14 | **Tokenization and Multilinguality** | [📖 阅读笔记](./lectures/14-tokenization-and-multilinguality.md) |
| 15 | **Interpretability** | [📖 阅读笔记](./lectures/15-interpretability.md) |
| 16 | **AI's Impact on Humanity** | [📖 阅读笔记](./lectures/16-ai-impact-on-humanity.md) |
| 17 | **Multimodality** | [📖 阅读笔记](./lectures/17-multimodality.md) |
| 18 | **LoRA Without Regret** | [📖 阅读笔记](./lectures/18-lora-without-regret.md) |
| 19 | **Open Questions in NLP** | [📖 阅读笔记](./lectures/19-open-questions-in-nlp.md) |

---

## 🧠 这门课真正建立的知识体系

### 1. Representation — 如何把语言变成可计算对象？

最早的 one-hot 只表达“身份”，不能表达“相似”。

Word2Vec / GloVe 的核心变化是：

```math
\text{symbol} \longrightarrow \text{continuous vector space}
```

语义关系开始可以由向量距离、点积和方向表达。

---

### 2. Neural Computation — 模型如何从误差中学习？

深度学习训练的底层机制是：

```math
\theta
\leftarrow
\theta-\eta\nabla_\theta \mathcal L
```

而反向传播本质上是 **计算图上的链式法则**。

从这里开始，NLP 从人工特征工程转向 representation learning。

---

### 3. Sequence Modeling — 如何建模上下文？

语言模型使用概率链式分解：

```math
P(x_{1:T})
=
\prod_{t=1}^T
P(x_t\mid x_{\lt t})
```

RNN 使用 hidden state 压缩历史：

```math
h_t=f(h_{t-1},x_t)
```

但顺序计算与长距离梯度传播成为结构性瓶颈。

---

### 4. Attention — 如何让 token 直接访问其他 token？

Scaled Dot-Product Attention：

```math
\mathrm{Attention}(Q,K,V)
=
\mathrm{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V
```

它可以理解为一个 **可微的、基于内容的软检索机制**。

Transformer 进一步移除 recurrence，使序列位置能够高度并行训练。

---

### 5. Pretraining — 如何获得通用语言能力？

Decoder-only LM 的核心目标：

```math
\mathcal L_{\text{CLM}}
=
-\sum_t
\log P_\theta(x_t\mid x_{\lt t})
```

大规模自监督学习使模型从：

```text
one task → one model
```

转变为：

```text
large-scale pretraining
        ↓
general language representation
        ↓
many downstream tasks
```

---

### 6. Post-training — 为什么 Base LM 还不是 Assistant？

Pretraining 学的是：

> 什么文本最可能接下来出现？

Assistant 还需要学习：

> 用户希望模型如何回答？

因此出现：

```text
Base Model
    ↓
SFT
    ↓
Preference Data
    ↓
RLHF / DPO
    ↓
Instruction-following Assistant
```

---

### 7. Efficient Adaptation — 大模型如何低成本适配？

LoRA 假设任务适配所需的权重更新近似低秩：

```math
W
=
W_0+
\frac{\alpha}rBA
```

其中：

```math
r\ll \min(d,k)
```

因此无需更新全部参数，就可以完成 domain / task adaptation。

---

### 8. RAG & Agents — 如何突破参数记忆边界？

RAG：

```text
Query
→ Retrieval
→ Evidence
→ Generation
```

Agent：

```text
Observation
→ Reasoning
→ Action
→ Tool
→ New Observation
→ ...
```

现代语言系统逐渐从单纯的：

```math
x\rightarrow y
```

演化为具备 **memory、retrieval、tools、verification 与 environment interaction** 的闭环系统。

---

### 9. Evaluation — “模型更强”到底是什么意思？

模型质量不是一个数字，而是多维向量：

```math
\text{Model Quality}
=
(
\text{Capability},
\text{Reliability},
\text{Safety},
\text{Efficiency},
\text{Usefulness}
)
```

Benchmark contamination、LLM-as-a-Judge bias、calibration 与 Goodhart's Law 都让现代评估越来越困难。

---

### 10. Reasoning — 推理时计算成为新的 Scaling Axis

传统 scaling 把主要计算放在训练阶段。

现代 reasoning system 进一步利用：

```text
Chain-of-Thought
Self-Consistency
Search
Verification
RL
Speculative Decoding
Adaptive Test-Time Compute
```

因此能力可以粗略理解为：

```math
\text{Performance}
=
f(
\text{training compute},
\text{test-time compute}
)
```

---

## 🔗 19 节 Lecture 之间最重要的因果链

### Word Vectors → Contextual Representation

静态 embedding 无法根据上下文改变词义，因此需要动态 contextual representation。

### RNN → Attention

RNN 的信息必须逐时间步传播，长距离依赖与训练并行性受限；Attention 允许位置直接交互。

### Attention → Transformer

Attention 加上 FFN、Residual、Normalization 和位置机制，形成可大规模扩展的 Transformer。

### Transformer → Pretraining

可扩展架构与大规模自监督数据结合，推动 foundation models。

### Pretraining → Post-training

next-token prediction 不等于 instruction following，因此需要 SFT 与 preference optimization。

### Post-training → PEFT

全量微调大模型代价高，Prompt / Prefix / Adapter / LoRA 等方法让模型低成本适配。

### Model → RAG / Agent System

参数记忆存在时效性、可验证性与可靠性限制，因此引入检索、工具、记忆与环境反馈。

### Agent → Evaluation / Reasoning

系统越复杂，传统单轮 benchmark 越不够用；同时搜索、验证、RL 与 test-time compute 又成为新的能力来源。

---

## 🔢 必须掌握的核心公式

### Skip-gram

```math
P(o\mid c)
=
\frac{\exp(u_o^\top v_c)}
{\sum_{w\in V}\exp(u_w^\top v_c)}
```

### Cross Entropy

```math
\mathcal L
=
-\sum_i y_i\log p_i
```

### Language Modeling

```math
P(x_{1:T})
=
\prod_{t=1}^T
P(x_t\mid x_{\lt t})
```

### RNN

```math
h_t
=
\tanh(W_hh_{t-1}+W_xx_t+b)
```

### Self-Attention

```math
\mathrm{Attention}(Q,K,V)
=
\mathrm{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V
```

### LoRA

```math
\Delta W=BA
```

```math
W=W_0+\frac{\alpha}rBA
```

### DPO

```math
\mathcal L_{\text{DPO}}
=
-\log\sigma
\left(
\beta
\left[
\log\frac{\pi_\theta(y_w\mid x)}{\pi_{ref}(y_w\mid x)}
-
\log\frac{\pi_\theta(y_l\mid x)}{\pi_{ref}(y_l\mid x)}
\right]
\right)
```

---

## 🛣️ 推荐学习路线

### 第一次系统学习

```text
L01 → L02 → L03 → ... → L19
```

严格按照课程顺序可以看到 NLP 技术为什么一步步演进。

### 已有深度学习基础，想快速进入 LLM

```text
L02 Word Vectors
        ↓
L03 Backpropagation
        ↓
L04 Language Models / RNN
        ↓
L05 Transformer
        ↓
L07 Pretraining
        ↓
L08 Post-training
        ↓
L09 PEFT
        ↓
L10 RAG & Agents
        ↓
L11 Evaluation
        ↓
L12–L13 Reasoning
```

### 想进入现代 NLP 研究

```text
L14 Tokenization & Multilinguality
L15 Interpretability
L16 AI's Impact on Humanity
L17 Multimodality
L18 LoRA Without Regret
L19 Open Questions in NLP
```

---

## 🧰 Prerequisites

推荐具备以下基础：

- **Python / PyTorch**
- **Linear Algebra**：向量、矩阵乘法、矩阵空间
- **Calculus**：偏导、链式法则
- **Probability**：条件概率、MLE、Expectation
- **Machine Learning**：loss、SGD、train/dev/test
- **Deep Learning**：MLP、activation、optimization

---

## 📖 如何使用这套笔记

每一篇 Lecture 都尽量按照下面的认知顺序组织：

```text
课程问题
   ↓
核心概念
   ↓
数学公式
   ↓
直觉解释
   ↓
工程意义
   ↓
失败模式 / 易错点
   ↓
Key Takeaways
```

建议不要只阅读。至少亲手推导一次：

- Skip-gram / Negative Sampling
- Softmax + Cross Entropy gradient
- RNN Backpropagation Through Time
- LSTM state update
- Scaled Dot-Product Attention
- Multi-Head Attention tensor shapes
- DPO objective
- LoRA parameter count

---

## 📂 Repository Structure

```text
CS224N-Notes/
├── README.md
└── lectures/
    ├── 01-introduction-and-history-of-nlp.md
    ├── 02-word-vectors.md
    ├── 03-backpropagation-and-neural-networks.md
    ├── 04-language-models-and-rnns.md
    ├── 05-attention-and-transformers.md
    ├── 06-final-projects-and-practical-tips.md
    ├── 07-pretraining.md
    ├── 08-post-training.md
    ├── 09-efficient-adaptation-peft.md
    ├── 10-rag-and-language-agents.md
    ├── 11-evaluation.md
    ├── 12-reasoning-part-1.md
    ├── 13-reasoning-part-2.md
    ├── 14-tokenization-and-multilinguality.md
    ├── 15-interpretability.md
    ├── 16-ai-impact-on-humanity.md
    ├── 17-multimodality.md
    ├── 18-lora-without-regret.md
    └── 19-open-questions-in-nlp.md
```

---

## ✅ 学完整门课后，你应该能够回答

- 为什么 Distributional Semantics 能产生有意义的词向量？
- Skip-gram 与 Negative Sampling 到底优化什么？
- Backpropagation 在矩阵计算图上究竟传播什么？
- RNN 为什么会产生梯度消失？LSTM 为什么能缓解？
- Attention 中 Query / Key / Value 分别是什么？
- 为什么 Scaled Dot-Product Attention 要除以 $\sqrt{d_k}$？
- Encoder-only、Decoder-only、Encoder-Decoder 的信息可见性有什么不同？
- Pretraining 为什么显著提高下游任务样本效率？
- SFT、RLHF、PPO 与 DPO 分别解决什么问题？
- LoRA 为什么可以用极少参数适配大模型？
- RAG 与 Fine-tuning 应该如何选择？
- Agent 与一次普通 LLM completion 的本质区别是什么？
- 为什么 benchmark 高分可能不能代表真实能力？
- CoT、Self-Consistency、GRPO 如何利用 test-time compute？
- Speculative Decoding 为什么能够在保持目标分布的同时加速？
- Tokenization 为什么会带来多语言计算成本差异？
- Interpretability 中“可读出”为什么不等于“因果使用”？
- Multimodal model 如何统一文本与视觉信号？
- 当高质量自然数据增长放缓后，NLP 还能沿哪些维度继续 scaling？

---

## 📎 Course Reference

本笔记以 **CS224N Winter 2026 的 19 节 Lecture 学习材料**为主线整理，并在讲解中补充必要的数学、工程直觉和章节联系。

> [!IMPORTANT]
> 这是一份学习型知识重构，不替代 Stanford 官方 slides、assignment、论文与课程页面。涉及课程政策、实验具体数字或论文原始结论时，应优先查阅一手材料。

---

## 🚀 Start Learning

**[Lecture 01 — Introduction and the History of NLP →](./lectures/01-introduction-and-history-of-nlp.md)**

---

<p align="center">
  <b>From Word Vectors to Reasoning Systems.</b><br/>
  CS224N is not just a course about NLP models — it is a roadmap of how modern language intelligence was built.
</p>
