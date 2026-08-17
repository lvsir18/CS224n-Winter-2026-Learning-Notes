# Lecture 10 — RAG and Language Agents

> **Stanford CS224N · Winter 2026**  
> 让 LLM 接入外部知识、记忆和工具：RAG、ReAct、Tool Use 与 Agent。

**关键词：** `RAG` · `Retrieval` · `Agents` · `ReAct` · `Tool Use`  
**课程主线来源：** https://www.dihengye.cn/cs224n/lectures/l10-rag-and-agents/

> [!NOTE]
> 这份笔记按“概念 → 数学 → 直觉 → 工程意义 → 易错点”组织，中文解释为主，保留关键英文术语。

## 1. 为什么参数内知识不够？
参数知识存在：
- 时效性差；
- 难验证来源；
- 容易混入错误事实。

RAG 把“记住一切”改成“需要时检索”。

## 2. RAG
```text
Query
→ Retriever
→ Top-k Documents
→ Context Construction
→ Generator
→ Answer
```

形式化：

```math
P(y\mid x)
\approx
\sum_{z\in\mathcal Z_k(x)}
P_\eta(z\mid x)P_\theta(y\mid x,z)
```

## 3. Sparse vs Dense Retrieval
Dense retrieval：

```math
q=f_q(x),\qquad d=f_d(z)
```

```math
s(x,z)=q^\top d
```

相比 BM25 等 sparse retrieval，它能匹配词面不同但语义相近的内容。

## 4. RAG Failure Decomposition
可粗略写成：

```math
P(\text{correct})
\approx
P(\text{retrieve evidence})
\times
P(\text{use evidence correctly}\mid \text{retrieved})
```

失败可能来自 query、chunking、retriever、reranker 或 generator。

## 5. Agent
轨迹：

```math
\tau=(o_0,a_0,o_1,a_1,\dots,o_T,a_T)
```

policy：

```math
a_t\sim\pi_\theta(a_t\mid h_t)
```

Agent 与普通 completion 的本质差别是：它会根据环境 observation 继续决策。

## 6. ReAct
```text
Thought
→ Action
→ Observation
→ Thought
→ ...
```

相比纯 CoT，多了真实外部反馈闭环。

## 7. Function Calling
工具集合：

```math
\mathcal T=\{(name_i,schema_i,fn_i)\}
```

模型生成结构化动作，执行后把结果放回 context。

生产系统必须考虑：
- schema validation；
- retry；
- error feedback；
- tool routing；
- permission control。

## 8. Toolformer
自监督流程：
1. 模型提议工具调用；
2. 执行工具；
3. 检查加入结果后后续 token loss 是否下降；
4. 只保留有效调用；
5. fine-tune。

## 9. Memory
Agent memory 可分：
- working memory；
- vector memory；
- structured DB；
- episodic history；
- parameter memory。

大 context window 不等于无限有效记忆，因为有成本与 lost-in-the-middle。

## 10. Tree-of-Thought
CoT 是单路径；ToT 维护搜索树：

```math
s=(x,z_1,\dots,z_i)
```

进行 generate → evaluate → search/backtrack。

## 11. RAG vs Fine-tuning
| 需求 | RAG | Fine-tuning |
|---|---|---|
| 新事实 | 强 | 弱/昂贵 |
| 引用来源 | 强 | 弱 |
| 改行为/风格 | 一般 | 强 |
| 动态知识 | 强 | 弱 |

## Key Takeaways
- RAG 把知识外置为可更新 memory。
- Agent 把 LLM 变成与环境交互的 policy。
- ReAct 将 reasoning 与 action 闭环结合。
- 可靠 Agent 是系统工程问题，不只是 prompt engineering。

---

[← Lecture 09](./09-efficient-adaptation-peft.md) · [🏠 总目录](../README.md) · [Lecture 11 →](./11-evaluation.md)
