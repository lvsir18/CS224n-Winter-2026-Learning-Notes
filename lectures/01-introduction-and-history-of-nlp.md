# Lecture 01 — Introduction and the History of NLP

> **Stanford CS224N · Winter 2026**  
> 语言技术从规则、统计学习走向 foundation models；本讲负责建立整门课的知识地图。

**关键词：** `NLP History` · `Paradigms` · `Foundation Models`  
**课程主线来源：** https://www.dihengye.cn/cs224n/lectures/l01-history-of-nlp/

> [!NOTE]
> 这份笔记按“概念 → 数学 → 直觉 → 工程意义 → 易错点”组织，中文解释为主，保留关键英文术语。

## 学习目标
- 理解 Symbolic NLP → Statistical NLP → Neural NLP → Foundation Models 的范式演进。
- 建立 CS224N 的统一视角：**表示、建模、训练、适配、检索、推理与评估**。
- 理解为什么语言不是纯符号匹配，而是带歧义、上下文、世界知识与社会约定的概率系统。

## 1. 语言建模的统一概率视角
语言序列 $x_{1:T}$ 可以由概率链式法则分解：

```math
P(x_{1:T})=\prod_{t=1}^{T}P(x_t\mid x_{\lt t})
```

这条公式后来会直接变成现代 autoregressive LM 的训练目标。现代 NLP 的关键转变是：不再手写所有语言规则，而是让模型从数据中学习条件分布。

## 2. 三次重要范式转变
### 2.1 Symbolic NLP
依赖词典、语法规则、知识库。优点是可解释，缺点是覆盖差、维护成本高、难处理长尾现象。

### 2.2 Statistical NLP
把任务写成概率推断：

```math
\hat y=\arg\max_y P(y\mid x)
```

典型方法包括 n-gram、HMM、CRF、统计机器翻译。关键思想是“从数据估计规则”。

### 2.3 Neural NLP / Foundation Models
神经网络进一步把 feature engineering 也交给模型：

```math
h=f_\theta(x),\qquad \hat y=g_\theta(h)
```

进入预训练时代后，范式变为：

```text
大规模自监督预训练
        ↓
少量任务/指令/偏好数据
        ↓
大量下游任务
```

## 3. 为什么语言难？
- **Ambiguity**：相同表面形式可能有不同语义。
- **Compositionality**：句义不是词义简单相加。
- **Long-range dependency**：指代、句法约束可能跨很远。
- **World knowledge**：语言经常省略常识。
- **Social context**：意义受文化、身份、语境影响。

## 4. 整门课的技术链
```mermaid
flowchart LR
A[Word Vectors] --> B[Neural Nets]
B --> C[RNN / LM]
C --> D[Attention]
D --> E[Transformer]
E --> F[Pretraining]
F --> G[Post-training]
G --> H[PEFT]
H --> I[RAG / Agents]
I --> J[Evaluation]
J --> K[Reasoning]
K --> L[Multilingual / Interpretability / Multimodal]
```

## 5. 一个统一研究框架
几乎所有现代 NLP 系统都能拆成：
1. representation；
2. architecture；
3. objective；
4. data；
5. optimization；
6. decoding / inference；
7. evaluation。

> [!IMPORTANT]
> 比较两个模型时，不要只比较参数量。训练数据、tokenizer、目标函数、post-training、解码预算和评估协议都会改变结果。

## 6. 易错点
> [!WARNING]
> **Language model 会续写，不等于 assistant 会帮助用户。** 后者需要 post-training / alignment。

> [!WARNING]
> **Benchmark 高分不自动等于真实世界理解。** 数据污染、题型模式和评估偏差都会让分数失真。

## Key Takeaways
- 现代 NLP 的主线是从数据中学习可迁移表示与条件分布。
- Transformer 只是基础设施，系统能力来自整个训练与推理栈。
- 后续 18 讲都可以看成在回答“如何构造、训练、适配、评估并使用语言模型”。

---

[← README](../README.md) · [🏠 总目录](../README.md) · [Lecture 02 →](./02-word-vectors.md)
