# Embedding 评测数据集调研笔记

## 一、为什么要用标准数据集

自己编几句话做练习，规模小、没有「标准答案」，无法客观衡量模型好坏。业界评估 embedding 模型效果有一套公认的标准——**MTEB（Massive Text Embedding Benchmark）**。

## 二、MTEB 与 C-MTEB

### MTEB

- 由 Hugging Face 联合多家机构发起的开源评测基准。
- 汇总了 **8 大类、上百个数据集**，统一标准评估任意 embedding 模型的综合能力。
- 8 大任务类型：检索（Retrieval）、语义相似度（STS）、分类（Classification）、聚类（Clustering）、重排序（Reranking）、配对分类（Pair Classification）、摘要（Summarization）、位序（Bitext Mining）。
- 官方排行榜：<https://huggingface.co/spaces/mteb/leaderboard>

### C-MTEB（中文版）

- 针对中文的 MTEB 子集，包含中文检索、分类、STS 等任务集。
- 由 BAAI（智源研究院）维护，与 `bge` 系列模型同团队。
- 官方 GitHub：<https://github.com/FlagOpen/FlagEmbedding/tree/master/research/C_MTEB>
- Hugging Face 数据集组织主页：<https://huggingface.co/C-MTEB>

## 三、常用中文数据集一览

| 数据集                          | 任务类型       | 说明                                             |
| ------------------------------- | -------------- | ------------------------------------------------ |
| `C-MTEB/AFQMC`                  | 语义相似度(STS) | 蚂蚁金融问题匹配，0/1 二分类                     |
| `C-MTEB/LCQMC`                  | 语义相似度(STS) | 哈工大通用问题匹配，0/1 二分类，规模约 26 万条  |
| `C-MTEB/BQ`                     | 语义相似度(STS) | 银行金融领域句子对匹配                           |
| `C-MTEB/PAWSX`                  | 语义相似度(STS) | 复述判断，结构相似但语义可能不同的「陷阱」样本   |
| `C-MTEB/STSB`                   | 语义相似度(STS) | 0~5 分连续打分，更细粒度                         |
| `C-MTEB/TNews`                  | 分类           | 今日头条新闻标题分类（15 个类别）                |
| `C-MTEB/IFlyTek`                | 分类           | App 应用描述分类（119 个类别）                   |
| `C-MTEB/T2Retrieval`            | 检索           | 大规模中文检索任务，query-passage 对             |
| `C-MTEB/DuRetrieval`            | 检索           | 百度网页检索数据                                 |
| `C-MTEB/CmedqaRetrieval`        | 检索           | 医疗问答检索                                     |
| `C-MTEB/CLSClusteringS2S`       | 聚类           | 论文标题聚类                                     |

## 四、AFQMC 与 LCQMC 详解（本项目重点使用）

### AFQMC（蚂蚁金融语义相似度数据集）

- **全称**：Ant Financial Question Matching Corpus
- **来源**：蚂蚁金服（支付宝）真实客服场景
- **领域**：金融 / 支付场景（花呗、借呗相关问题）
- **标签**：0/1 二分类，1 表示两句话问的是同一件事
- **规模**：约 3.8 万条训练数据
- **示例**：
  ```
  "蚂蚁花呗逾期还款有什么影响" <-> "花呗逾期还款会怎么样"   label=1
  "蚂蚁花呗支付金额有什么限制" <-> "为什么我的花呗不能使用"   label=0
  ```

### LCQMC（哈工大问题匹配数据集）

- **全称**：Large-scale Chinese Question Matching Corpus
- **来源**：哈尔滨工业大学发布
- **领域**：通用、开放域的问题匹配
- **标签**：0/1，判断两个问题语义是否等价
- **规模**：约 26 万条句子对，比 AFQMC 大不少
- **示例**：
  ```
  "怎么样才能不長胖" <-> "如何才能不发胖"   label=1
  "我喜欢日本和服" <-> "我不喜欢日本和服"   label=0
  ```

**两者区别**：AFQMC 更垂直（金融领域），LCQMC 更通用（开放域问题）。

## 五、两种评测方式

### 方式 A：用 `mteb` 库跑官方标准评测（最规范）

```python
import mteb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
tasks = mteb.get_tasks(tasks=["AFQMC"])
evaluation = mteb.MTEB(tasks=tasks)
results = evaluation.run(model, output_folder="results")
```

跑出来的分数与 Hugging Face 排行榜上其他模型**可直接对比**。

### 方式 B：自己加载数据集做练习（更直观，本项目采用）

```python
from datasets import load_dataset
from sentence_transformers import SentenceTransformer, util
import numpy as np
from scipy.stats import pearsonr

model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
dataset = load_dataset("C-MTEB/LCQMC", split="validation").select(range(300))

emb1 = model.encode(dataset["sentence1"], batch_size=32)
emb2 = model.encode(dataset["sentence2"], batch_size=32)
sims = np.array([util.cos_sim(emb1[i], emb2[i]).item() for i in range(len(dataset))])
labels = np.array(dataset["label"])

print("label=1 平均相似度:", sims[labels == 1].mean())
print("label=0 平均相似度:", sims[labels == 0].mean())
corr, _ = pearsonr(sims, labels)
print("皮尔逊相关系数:", corr)
```

> 详见 `scripts/06_real_dataset_eval.py`。

## 六、数据集缓存

- `load_dataset(...)` 首次运行会下载数据并转为 Arrow 格式缓存到本地。
- 缓存路径：`C:\Users\<用户名>\.cache\huggingface\datasets`
- 之后再次运行直接读本地缓存，无需联网。
- 如需自定义缓存位置：`$env:HF_HOME = "D:\huggingface_cache"`

## 七、参考链接

- MTEB 排行榜：<https://huggingface.co/spaces/mteb/leaderboard>
- C-MTEB GitHub：<https://github.com/FlagOpen/FlagEmbedding/tree/master/research/C_MTEB>
- Hugging Face C-MTEB 数据集列表：<https://huggingface.co/C-MTEB>
- Hugging Face Datasets 搜索（搜 C-MTEB）：<https://huggingface.co/datasets?search=C-MTEB>
