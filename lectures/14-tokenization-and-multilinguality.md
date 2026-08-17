# Lecture 14 — Tokenization and Multilinguality

> **Stanford CS224N · Winter 2026**  
> Tokenization 是模型架构的一部分：它直接影响多语言表示、成本与公平性。

**关键词：** `Tokenization` · `BPE` · `SentencePiece` · `Multilinguality`  
**课程主线来源：** https://www.dihengye.cn/cs224n/lectures/l14-tokenization-and-multilinguality/

> [!NOTE]
> 这份笔记按“概念 → 数学 → 直觉 → 工程意义 → 易错点”组织，中文解释为主，保留关键英文术语。

## 1. Word 与 Token 不同
语言中的“词”边界并不统一。中文、黏着语、代码、emoji 都说明 word-level segmentation 不是通用建模单位。

Token 是 LM 实际处理的离散单元。

## 2. 三种粒度
### Word-level
语义直观，但 vocabulary 巨大且有 OOV。

### Character-level
几乎无 OOV，但序列长。

### Subword-level
在 vocabulary size 与 sequence length 之间折中，是现代 LLM 主流。

## 3. BPE
流程：

```text
初始化基础符号
→ 统计相邻 pair
→ 合并最高频 pair
→ 重复直到词表达到预算
```

高频字符串会被编码成较少 token，低频词保留为多个 subword。

## 4. BPE 的隐含代价
BPE 不是直接优化 downstream likelihood，而是频率驱动压缩。于是 token 数与训练语料分布强相关：

```math
\text{token count}
=
f(\text{frequency},\text{script},\text{corpus})
```

## 5. WordPiece / Unigram / SentencePiece
- **WordPiece**：使用基于 likelihood/score 的合并标准。
- **Unigram LM**：从大词表开始逐步删 token。
- **SentencePiece**：直接处理原始 Unicode 字符串，不要求先按空格预分词。

## 6. Byte-level
以 UTF-8 byte 为底层单位：
- 无 OOV；
- 可表示任意字符串；
- 对 code/混合脚本友好。

但某些非拉丁文字可能消耗更多 token。

## 7. Tokenization 与计算成本
Attention：

```math
O(n^2d)
```

若同一句话在某语言中 token 数翻倍：

```math
n\rightarrow2n
```

attention score 计算近似变成 4 倍。

> [!IMPORTANT]
> Tokenization 会直接影响多语言模型的成本公平性。

## 8. Multilingual Training
同一模型学习多语言：

```math
P_\theta(x\mid \ell)
```

共享参数可带来 cross-lingual transfer，但也会产生 capacity competition。

## 9. Curse of Multilinguality
固定参数量下：

```math
\text{more languages}
\not\Rightarrow
\text{better each language}
```

需在 vocabulary、data mixture、capacity 之间折中。

## 10. Temperature Sampling
为防止高资源语言统治，可用：

```math
p_\ell\propto n_\ell^\alpha,\quad0\lt \alpha\lt 1
```

降低头部语言采样占比，提高低资源语言可见性。

## 11. Cross-lingual Transfer
共享表示可产生：
- zero-shot transfer；
- multilingual retrieval；
- translation；
- code-switching。

但效果受 tokenizer、语言相似度、数据质量和 capacity 共同影响。

## Key Takeaways
- Token 是模型单位，不等于 linguistic word。
- BPE 是频率驱动的 subword 压缩算法。
- Tokenizer 会改变模型的 sequence length、成本和多语言公平性。
- 多语言学习同时存在 transfer 与 interference。

---

[← Lecture 13](./13-reasoning-part-2.md) · [🏠 总目录](../README.md) · [Lecture 15 →](./15-interpretability.md)
