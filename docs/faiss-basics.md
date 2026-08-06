# FAISS 基础概念笔记

> 本篇接续 `embedding-basics.md` 第七部分「从练习到生产」。那里提到练习阶段用 `util.cos_sim` 暴力计算，进阶阶段引入 Faiss。本篇讲清楚 Faiss 是什么、为什么需要它、怎么用。

## 一、为什么需要 FAISS

在 `embedding-basics.md` 的练习里，我们判断两句话是否相似，用的是 `util.cos_sim` 逐对计算。这在小规模数据上没问题，但场景一旦放大就会扛不住：

```
假设你已把 100 万篇文档提前 embedding 成向量，存了起来。
用户提问时，把 query 转成向量，要在这 100 万个向量里找最相似的 top-5。
```

暴力做法是：query 向量与这 100 万个向量**逐一算一次相似度**，再排序取前 5。每次查询要做 100 万次计算 —— 太慢，生产环境不可接受。

**FAISS 就是用来解决「在大量稠密向量中快速找最相似的 k 个」这件事的库。**

## 二、FAISS 是什么

- **全称**：Facebook AI Similarity Search，由 Meta（Facebook）开源。
- **定位**：一个专门做**稠密向量高效检索**的 C++ 库（提供 Python 绑定 `faiss-cpu` / `faiss-gpu`）。
- **只做一件事**：给定向量集合 + 一个查询向量，快速返回最相似的 k 个。
- **不是数据库**：它不存原文、不存元数据（如文档标题、作者、时间）、不支持「先按条件过滤再检索」。它纯粹是一个**向量检索引擎**。

> **与 embedding 的关系**：embedding 模型负责「文本 → 向量」，FAISS 负责「向量 → 找最相似的」。两者是流水线上前后相邻的两个环节，职责完全分离。

```
文档集合 ──embedding 模型──▶ 向量集合 ──存入──▶ FAISS Index
                                              ▲
用户提问 ──embedding 模型──▶ query 向量 ──检索──┘  ──▶ top-k 最相似向量
```

## 三、核心概念：Index（索引）

FAISS 的核心对象叫 **Index**，可以类比为「一本为快速查找而特别编排的目录」。

- `add(vectors)`：把向量集合加进索引。
- `search(query, k)`：给定查询向量，返回最相似的 k 个的**距离**和**下标**。

```python
import faiss
import numpy as np

# 3 个 512 维的向量（实际由 embedding 模型生成，这里用随机数示意）
data = np.random.rand(3, 512).astype("float32")
query = np.random.rand(1, 512).astype("float32")

index = faiss.IndexFlatL2(512)   # 创建一个 L2 距离的索引，512 是向量维度
index.add(data)                  # 加入向量
distances, indices = index.search(query, k=2)  # 找最相似的 2 个
print(indices)        # 最相似向量的下标，如 [[2, 0]]
print(distances)      # 对应的距离，越小越相似
```

> **注意一：数据类型必须是 float32**
>
> FAISS 要求输入是 `np.float32`。embedding 模型默认产出的可能是 `float32` 也可能是 `float64`，喂给 FAISS 前最好显式 `.astype("float32")`，否则会报错。

> **注意二：FAISS 返回的是下标，不是原文**
>
> FAISS 只存向量、只认下标。查到下标 `2` 后，要自己用一个列表/字典把下标 `2` 映射回原文「第 2 篇文档」。这是它「不是数据库」的体现。

## 四、最简单的开始：IndexFlatL2（暴力但精确）

`Flat` 系列是 FAISS 里最简单的一种：**不压缩、不近似，把向量原样存下来**，查询时与每个向量逐一计算距离。

- 优点：结果**精确**，100% 召回，是其它方法的「金标准」。
- 缺点：慢，O(N)；内存随向量数线性增长。
- 适用：数据量小（几万到几十万），或对召回率要求极高的场景。

与之对应的还有 `IndexFlatIP`（IP = Inner Product，内积），用于「归一化后等价于余弦相似度」的场景，见第六节。

## 五、当向量变多：近似最近邻（ANN）

数据量到百万、千万级时，`Flat` 的逐一比较太慢。此时采用 **ANN（Approximate Nearest Neighbor，近似最近邻）** 思路：**用一点点精度换大幅度的速度提升**。

核心有两条技术路线，常组合使用：

| 路线 | 思路 | 代价 |
| ---- | ---- | ---- |
| **分桶（IVF）** | 把向量空间切成很多小区域，查询时只在 query 所在区域及其邻近区域内找，不必扫全部 | 可能漏掉落在其它区域的相似向量（召回率下降） |
| **压缩（PQ）** | 不存完整向量，存压缩后的近似表示，计算更快、内存更省 | 距离是近似值，不够精确 |

实际工程中最常用的是把它们组合起来：**先 IVF 粗筛缩小范围，再在桶内用 PQ 精排**，兼顾速度与精度。

## 六、常用 Index 类型对比

| Index 类型 | 是否压缩 | 是否精确 | 速度 | 内存 | 适用场景 |
| ---------- | -------- | -------- | ---- | ---- | -------- |
| `IndexFlatL2` / `IndexFlatIP` | 否 | 精确 | 慢 | 大 | 数据量小，追求 100% 召回，或作为基准 |
| `IndexIVFFlat` | 否 | 近似 | 中 | 中 | 中等规模，桶内仍存原始向量，精度可控 |
| `IndexIVFPQ` | 是（PQ） | 近似 | 快 | 小 | 大规模数据，速度与内存都敏感 |

> **选型建议**：入门先用 `IndexFlatL2` 跑通流程；数据上量后换 `IndexIVFFlat`；到百万级且内存吃紧再上 `IndexIVFPQ`。不要一上来就用最复杂的索引——简单优先（KISS）。

## 七、归一化与余弦相似度（接续 embedding-basics 第三节）

`embedding-basics.md` 第三节提到，语义相似度最常用的是**余弦相似度**。但 FAISS 内置的距离度量只有两种：

- `L2`：欧氏距离（越小越相似）。
- `IP`：内积（越大越相似）。

**FAISS 没有直接的「余弦相似度」选项**，但有个等价技巧：先把所有向量 **L2 归一化**（让每个向量长度为 1），归一化后向量的内积就等于其余弦相似度。于是「归一化 + IndexFlatIP」= 余弦相似度检索。

```python
import faiss
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-zh-v1.5")  # 512 维

docs = ["我喜欢吃苹果", "今天天气不错", "苹果公司发布新手机"]
vectors = model.encode(docs, normalize_embeddings=True).astype("float32")  # 关键：归一化

index = faiss.IndexFlatIP(512)   # 用内积索引
index.add(vectors)

query = model.encode(["水果好吃"], normalize_embeddings=True).astype("float32")
scores, indices = index.search(query, k=2)   # scores 就是余弦相似度
print(indices, scores)
```

> **注意三：bge 模型推荐归一化**
>
> `bge` 系列模型官方建议在检索时对向量做 L2 归一化，再用内积（或余弦）做相似度。`encode(..., normalize_embeddings=True)` 是 `sentence-transformers` 提供的便捷参数。

## 八、典型流程

```mermaid
flowchart TD
    A["文档集合"] -->|embedding 模型| B["向量集合\nfloat32, 已归一化"]
    B -->|index.add| C["FAISS Index"]
    C --> D{是否需要持久化?}
    D -->|是| E["write_index / read_index\n保存到磁盘文件"]
    E --> F["下次启动 read_index 加载"]
    D -->|否| G["仅内存使用"]
    G --> H["index.search(query, k)"]
    F --> H
    H --> I["返回: 距离 + 下标"]
    I --> J["用下标映射回原文"]
    J --> K["top-k 相关文档"]
```

FAISS 支持把索引保存到磁盘文件、下次直接加载，避免每次启动都重新 add 一遍：

```python
faiss.write_index(index, "docs.index")       # 保存
index = faiss.read_index("docs.index")       # 加载
```

## 九、FAISS 的边界：从 FAISS 到向量数据库

FAISS 是「向量检索引擎」，不是「向量数据库」。两者的差别：

| 能力 | FAISS | 向量数据库（Milvus / Chroma / Qdrant） |
| ---- | ----- | ------------------------------------- |
| 向量检索 | 核心能力 | 核心能力（内部常直接用 FAISS 作引擎） |
| 存原文 / 元数据 | 不支持 | 支持 |
| 条件过滤（如「只搜 2024 年的文档」） | 不支持 | 支持 |
| 增删改、持久化、分布式 | 弱 | 完整支持 |

`embedding-basics.md` 第七部分的「生产阶段」对应的就是这一层：到生产规模、需要元数据和过滤时，直接用向量数据库；而它们的检索底层往往就是 FAISS。理解了 FAISS，再去看 Milvus / Chroma 会非常顺。

## 十、安装与参考

本项目用 `uv` 管理依赖，安装 FAISS：

```bash
uv add faiss-cpu          # CPU 版，入门足够
# uv add faiss-gpu        # GPU 版，需要 CUDA 环境
```

- FAISS 官方仓库：<https://github.com/facebookresearch/faiss>
- FAISS 官方教程：<https://faiss.ai>
- 本项目接续阅读：`docs/embedding-basics.md` 第七部分「从练习到生产」
