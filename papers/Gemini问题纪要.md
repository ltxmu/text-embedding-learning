# Gemini Embedding 2: A Native Multimodal Embedding Model from Gemini

## 关于论文提出背景的若干问题
### Q1：基于我现在的认知（SBERT+SimCSE+E5+LLM2Vec），了解一下Gemini embedding 2提出的背景
好，基于你 SBERT/SimCSE/E5/LLM2Vec 的认知，我讲清 Gemini Embedding 2 登场前的背景。

**一、回到 2026 年中：多模态时代的句向量需求**

前面四篇的演进回顾

SBERT(2019)：encoder BERT + NLI 分类
SimCSE(2021)：encoder BERT + 对比学习
E5(2024)：decoder LLM + LLM合成数据
LLM2Vec(2024)：decoder LLM + 双向化改造

到 LLM2Vec 为止，句向量研究解决了：
- 文本语义表示（SBERT/SimCSE）
- 用强 LLM 当骨干（E5）
- decoder 改造成编码器（LLM2Vec）

但都聚焦"纯文本"——只处理文字。

**二、2025-2026 年的新需求：多模态**

LLM 时代走向多模态

2025-2026 年，大模型走向多模态：
GPT-4o、Gemini、Claude 等都支持：
    - 文本
    - 图像
    - 音频
    - 视频

用户不只搜文字，还要：
    - "找这张图片相关的文章"
    - "找这段音频的转写文本"
    - "找和这个视频片段相似的描述"

RAG 也走向多模态

传统 RAG：文本检索 → 喂给 LLM
多模态 RAG：
    - 文本+图像混合检索
    - 给图片找相关文字描述
    - 给文字找相关图片
    - 跨模态匹配

纯文本句向量不够用了——需要"能处理多种模态的统一嵌入"。

**三、纯文本句向量的局限（多模态场景下）**

**问题一：跨模态检索做不到**

传统文本句向量模型：
    只能编码文本 → 文本向量
    无法编码图像 → 没有图像向量
    → 无法做"文本找图像"或"图像找文本"

例：
    用户上传一张猫的图片，问"找类似图片"
    → 纯文本模型无法编码图片
    → 检索不了

**问题二：模态割裂**

已有做法（多模态检索的传统方案）：
    - 文本编码器（如 SBERT）→ 文本向量
    - 图像编码器（如 CLIP 的视觉塔）→ 图像向量
    - 两个独立模型，向量空间不统一
    → 文本向量和图像向量没法直接比距离
    → 跨模态匹配困难

**问题三：统一表示的需求**

理想需求：
    一个模型 → 文本/图像/音频都能编码
    → 编码到同一向量空间
    → 文本向量、图像向量、音频向量可直接比距离
    → 跨模态检索自然支持

**四、已有的多模态嵌入尝试**

CLIP（2021）—— 双塔多模态的先驱

CLIP：
    文本编码器 + 图像编码器（两个塔）
    对比学习让图文匹配
    → 但文本和图像是两个独立塔
    → 向量空间需要靠对比学习对齐
    → 不是"一个统一模型"

多模态 LLM 的发展（2024-2025）

GPT-4o、Gemini、LLaVA 等：
    - 能同时理解文本和图像
    - 但它们是"生成模型"，不是"嵌入模型"
    - 没有专门产出统一嵌入的能力

E5/LLM2Vec 的局限

E5、LLM2Vec：
    - 用 decoder LLM 改造
    - 但只处理文本
    - 没解决多模态嵌入

**五、Gemini Embedding 2 的定位**

要解决的问题


> 如何用一个模型统一编码文本/图像等多模态内容，产出跨模态可比的嵌入？


关键词："native multimodal"

回忆我们前面读 SBERT 时讲过这篇是"原生多模态"——
- 不是"文本塔+图像塔"的拼装（像 CLIP）
- 而是一个模型原生支持多模态
- 文本/图像/音频进同一个模型，出同一向量空间

工业前沿定位

Gemini Embedding 2（2026.05）：
    - Google 的工业级嵌入模型
    - 原生多模态
    - 当前工业前沿
    - 读它能了解"现在走到哪了"

**六、和前面四篇的关系**

SBERT/SimCSE：纯文本，encoder BERT 时代
E5/LLM2Vec：纯文本，decoder LLM 时代
Gemini Embedding 2：多模态，工业前沿

→ Gemini 是"从纯文本走向多模态"的代表作
→ 也是读这篇能了解"当前 SOTA 走向"

**七、为什么放在最后读**

读 Gemini Embedding 2 的价值：
1. 看当前工业前沿——Google 的最新嵌入模型
2. 看多模态嵌入怎么做——原生多模态的实现
3. 看前面演进的归宿——SBERT→SimCSE→E5→LLM2Vec 的思路在多模态时代怎么延续
4. 分享会收尾——给听众"现在走到哪了"的图景

**八、基于你认知的承接**

你已经理解：
- SBERT/SimCSE：纯文本对比学习
- E5：用 LLM 造数据
- LLM2Vec：decoder 双向化改造

Gemini Embedding 2 在此基础上做关键跃迁：
- 从"纯文本"到"多模态"
- 从"研究方法"到"工业级系统"
- 从"双塔拼装"到"原生统一"

所以 Gemini 是这条线的收尾——把句向量研究带入多模态工业时代。

**九、三个核心背景问题（为读原文铺垫）**


| 问题 | 前面的答案 | Gemini 要回答 |
|---|---|---|
| 处理什么模态 | 纯文本 | 多模态（文本+图像+...） |
| 模型结构 | decoder LLM 改造 | 原生多模态模型 |
| 定位 | 研究方法 | 工业级 SOTA 系统 |

## 摘要部分
### Q1：先阅读原文帮助我理解
拿到完整摘要了，含 Figure 1 概念图。我逐句解读，重点把"原生多模态"和与前面四篇的差异讲清。

Gemini Embedding 2 摘要逐句解读

第 1 句：核心定位


> "We introduce Gemini Embedding 2, a native multimodal embedding model that allows embedding video, audio, image, and
> text modalities in a unified representation space."


三个关键词：

1. native multimodal（原生多模态）——这是和 CLIP 等的关键区别
2. 四种模态：video、audio、image、text
3. unified representation space（统一表示空间）——所有模态映射到同一向量空间

对比前面四篇：
- SBERT/SimCSE/E5/LLM2Vec：只处理 text
- Gemini Embedding 2：video+audio+image+text 四种模态

第 2 句：怎么实现多模态（重要）


> "We leverage the multimodal capabilities of Gemini to produce embeddings for arbitrary combinations of interleaved
> inputs across all these modalities that generalize well across a wide variety of tasks."


三个关键点：

1. leverage the multimodal capabilities of Gemini
    - 用 Gemini 本身的多模态能力（不是从头训多模态编码器）
    - Gemini 是 Google 的多模态大模型，已具备图文音视频理解能力
    - Gemini Embedding 2 = 把 Gemini 改造成嵌入模型
2. arbitrary combinations of interleaved inputs
    - "交错输入"——不是单一模态，是任意组合
    - 例：文本+图片混合的文档、带音频的视频片段
    - 这比"单一模态"更难，更贴近真实场景
3. generalize well across a wide variety of tasks
    - 泛化到多种任务

对比 E5/LLM2Vec：
- E5：用 Mistral（文本 LLM）+ GPT-4 造数据
- LLM2Vec：用 decoder LLM（文本）+ 双向化
- Gemini Embedding 2：直接用多模态 Gemini 当骨干——不需要从文本 LLM 改造

第 3 句：训练方法


> "Applying large-scale contrastive learning in a multi-task multi-stage training setup, we achieve state-of-the-art
> performance on key embedding benchmarks"


训练方法：
- large-scale contrastive learning（大规模对比学习）——继承 SimCSE/E5 的对比学习
- multi-task（多任务）——同时优化多种任务
- multi-stage（多阶段）——分阶段训练

对比前面：
- SimCSE：单任务对比学习
- E5：单阶段（合成数据微调）
- LLM2Vec：两阶段（MNTP+SimCSE）
- Gemini Embedding 2：多任务多阶段——更复杂，工业级

结果：在关键嵌入 benchmark 上 SOTA，覆盖：
- unimodal（单模态）检索
- cross-modal（跨模态）检索
- multimodal（多模态）检索

第 4 句：具体分数（原文数据）


> "our embedding model demonstrates strong performance (with a score of 62.9 R@1 on MSCOCO, 68.8 NDCG@10 on Vatex,
> 69.9 on MTEB multilingual and 84.0 on MTEB Code) across a variety of tasks surpassing the performance of specialized
> models."


四个分数：


| benchmark | 分数 | 任务 |
|---|---|---|
| MSCOCO | 62.9 R@1 | 图文检索（图像找文本） |
| Vatex | 68.8 NDCG@10 | 视频文本检索 |
| MTEB multilingual | 69.9 | 多语言文本嵌入 |
| MTEB Code | 84.0 | 代码嵌入 |


关键声明："surpassing the performance of specialized models"——超越专门模型。

意思：
    MSCOCO 图文检索 → 超专门的图文模型
    MTEB multilingual → 超专门的多语言文本模型
    MTEB Code → 超专门的代码模型

→ 一个模型打败多个专门模型——"通用胜专用"

对比前面：
- E5 MTEB 英文 66.6
- LLM2Vec MTEB 56.80（无监督）/65.01（监督，只公开数据）
- Gemini MTEB multilingual 69.9——多语言都比前面英文强，且是四模态统一

第 5 句：应用场景


> "These unified capabilities make Gemini Embedding 2 a promising candidate for downstream use cases such as RAG,
> recommendation and search."


应用：
- RAG（检索增强生成）——多模态 RAG
- recommendation（推荐）
- search（搜索）

对比前面：E5 也强调 RAG，但纯文本；Gemini 是多模态 RAG。

第 6 句：零样本泛化（重要亮点）


> "its robust zero-shot performance across distinct fields – from astronomy and bioscience to fine arts and the
> culinary arts – establishes it as a highly reliable, out-of-the-box representation even for specialized domains."


零样本泛化：
- 天文学、生物科学、美术、烹饪等专业领域
- zero-shot（不用领域数据微调）
- "out-of-the-box"（开箱即用）

意义：不只通用任务强，连专业领域都能零样本用——可靠性高。

摘要整体逻辑

1. 核心定位：原生多模态嵌入模型，video/audio/image/text统一空间
2. 实现：用Gemini多模态能力，支持交错输入任意组合
3. 训练：大规模对比学习，多任务多阶段
4. 结果：MSCOCO 62.9/Vatex 68.8/MTEB多语言69.9/MTEB代码84.0，超专门模型
5. 应用：RAG/推荐/搜索
6. 零样本：专业领域（天文/生物/美术/烹饪）开箱即用

Figure 1：概念图（原文）

Gemini Embedding 2
    ↓
输入：text/image/video/audio（及组合）
    ↓ natively processes（原生处理）
统一高维向量空间（Up to 3072 dimensional vectors）
    → 跨模态语义关系

三个要点：
1. 原生处理异构输入（文本/图像/视频/音频/文档及组合）
2. 映射到单一统一高维向量空间
3. 向量维度最高 3072（比 E5 的 4096 小，但比 SBERT/SimCSE 的 768 大）

Gemini Embedding 2 vs 前面四篇系统对比


| 维度 | SBERT/SimCSE | E5 | LLM2Vec | Gemini Embedding 2 |
|---|---|---|---|---|
| 模态 | 纯文本 | 纯文本 | 纯文本 | video+audio+image+text |
| 骨干 | encoder BERT | decoder Mistral | decoder LLM（双向化） | Gemini（原生多模态） |
| 训练 | 对比学习 | 单阶段+合成数据 | 三步法（Bi+MNTP+SimCSE） | 多任务多阶段对比 |
| 数据 | NLI/Wiki | GPT-4合成 | 公开数据 | 多模态配对数据 |
| 定位 | 研究方法 | 研究方法 | 研究方法 | 工业级SOTA系统 |
| 评测 | STS | MTEB/BEIR | MTEB | MSCOCO/Vatex/MTEB多语言/MTEB代码 |
| 维度 | 768 | 4096 | - | 3072 |


三个核心转折（摘要传达）

**转折一：从纯文本到多模态**

SBERT/SimCSE/E5/LLM2Vec：纯文本
Gemini Embedding 2：video+audio+image+text 四模态统一

→ 这是最大的范式跃迁
→ 适配多模态时代需求

**转折二：从改造到原生**

E5/LLM2Vec：用文本 decoder LLM 改造
Gemini Embedding 2：用 Gemini（已多模态）原生支持

→ 不需要从文本改造，直接用多模态骨干
→ 简化且更强

**转折三：从研究到工业级系统**

SBERT/SimCSE/E5/LLM2Vec：研究方法，强调创新点
Gemini Embedding 2：工业级系统，强调SOTA+多场景应用

→ 这是分享会收尾的"现在走到哪了"

关键认知：原生多模态 vs 双塔

摘要暗示（引言会详讲）：
传统多模态嵌入（CLIP/ALIGN/SigLIP/CoCa）：
    - 文本编码器 + 图像编码器（两个塔）
    - 用配对数据对齐两个空间
    - late-fusion（晚融合）
    - unimodal 强但 cross-modal 弱

Gemini Embedding 2：
    - 原生多模态（一个模型处理所有模态）
    - 不分塔，直接统一
    - "native"是关键词

→ "native multimodal"是 Gemini Embedding 2 的核心卖点——区别于 CLIP 等双塔方案。

**一句话总结摘要**


> Gemini Embedding 2摘要：原生多模态嵌入模型，video/audio/image/text四模态映射到统一向量空间（最高3072维）。实现：用Ge
> mini本身多模态能力（不是从文本LLM改造），支持交错输入任意组合（如文图混合文档），泛化多种任务。训练：大规模对比学习
> ，多任务多阶段。结果四个分数：MSCOCO图文检索62.9 R@1、Vatex视频文本68.8
> NDCG@10、MTEB多语言69.9、MTEB代码84.0——超越专门模型（通用胜专用）。应用：RAG/推荐/搜索（多模态RAG）。零样本泛化：天
> 文/生物/美术/烹饪等专业领域开箱即用。对比前面四篇：从纯文本到四模态统一、从改造文本LLM到用原生多模态Gemini、从研究方
> 法到工业级SOTA系统、评测从STS/MTEB到MSCOCO/Vatex/MTEB多语言/MTEB代码。三个核心转折：①纯文本→多模态（最大范式跃迁）②
> 文本LLM改造→原生多模态骨干（不需改造）③研究方法→工业级系统。核心卖点"native
> multimodal"区别于CLIP/ALIGN/SigLIP/CoCa的双塔late-fusion方案——一个模型原生处理所有模态不分塔。

### Q2：有Gemini embedding 1这个模型吗？
对，有 Gemini Embedding 1。我讲清两个版本的关系。

**一、Gemini Embedding 1 确实存在**

Google 在 Gemini Embedding 2 之前发布过 Gemini Embedding（第 1 代，可叫 v1）。

v1 的基本情况

Gemini Embedding（v1）：
    - Google 早期发布的嵌入模型
    - 基于 Gemini 多模态能力
    - 通过 Google API 提供（如 text-embedding-004 等接口）
    - 当时在 MTEB 等榜单表现不错

v1 的定位

v1：初代，奠定"Gemini 当嵌入模型"的基础
v2：本文，进一步强化（原生多模态、多任务多阶段、更强SOTA）

**二、v2 相对 v1 的提升（从摘要看）**

回忆摘要的标题"A Native Multimodal Embedding Model"——v2 强调 native multimodal：

v2 的关键提升（相对 v1 推测，原文会详述）：
    1. native multimodal（原生多模态更彻底）
    2. 四模态统一（video+audio+image+text）
    3. 交错输入支持（文图混合文档等）
    4. 多任务多阶段训练
    5. 零样本专业领域泛化

注意：v1 可能多模态能力有限或不够"原生"，v2 明确把"原生多模态"作为核心卖点。

**三、和前面论文命名惯例的关系**

这其实是论文常见命名：
SBERT → 没有SBERT2（用版本号区分如 base/large）
SimCSE → 没有SimCSE2
E5 → 有前作(2022)和本文(2024)都叫E5（靠年份区分）
LLM2Vec → 单一
Gemini Embedding → v1（初代）+ v2（本文，用"2"区分）

Gemini Embedding 用"2"——明确表示这是第二版，是迭代改进。

**四、一个澄清：v1 和 v2 的关系**

v1（Gemini Embedding）：
    - Google 早期多模态嵌入尝试
    - 通过 API 提供服务

v2（Gemini Embedding 2，本文）：
    - 在 v1 基础上深化
    - 强调原生多模态 + 多任务多阶段
    - 论文形式发布（v1 可能没有详细论文）

关键：v1 多是产品/API 形式，v2 是论文+产品双重发布——所以读 v2 能看到详细技术。

**五、一句话总结**


> 对，有Gemini Embedding 1（v1）——Google早期多模态嵌入模型，通过API提供服务（如text-embedding接口），奠定"Gemini当嵌入
> 模型"基础。v2（本文）是迭代改进，强调native
> multimodal（原生多模态更彻底）、四模态统一(video+audio+image+text)、交错输入支持、多任务多阶段训练、零样本专业领域泛
> 化。v1多是产品/API形式，v2是论文+产品双重发布所以能看到详细技术。命名惯例：Gemini
> Embedding用"2"明确表示第二版迭代改进，类似E5前作(2022)和本文(2024)都叫E5靠年份区分。

### Q3：Gemini 本身的多模态能力是如何实现的？需要对这个有概念吗？
好问题。我直接回答你两个问题：需要有什么概念，以及怎么实现的。

**一、需要什么概念——三个层次**

读 Gemini Embedding 2，对 Gemini 本身的多模态能力，你需要掌握的层次有限：

需要掌握的（够了）

1. Gemini 是多模态大模型——能同时处理文本+图像+视频+音频
2. Gemini 内部有跨模态理解能力——不靠两个塔拼装
3. Gemini Embedding 2 借用这个能力做嵌入——不是从头训

不需要深究的（太底层）

- Gemini 具体架构（transformer 层数、注意力机制细节）
- 多模态预训练的具体数据配比
- 视觉编码器的具体实现

结论：你有"三句话概念"就够读这篇了，不用深究 Gemini 内部。

**二、Gemini 多模态能力怎么实现——简化讲**

核心思路：原生多模态（不是双塔拼装）

传统多模态方案（CLIP 等，双塔）：
    文本编码器（处理文本）→ 文本向量
    图像编码器（处理图像）→ 图像向量
    两个独立塔，靠对比学习对齐两个空间

Gemini（原生多模态）：
    一个统一模型
    → 文本/图像/视频/音频进同一模型
    → 内部统一处理
    → 出同一向量空间

怎么做到原生——三个关键

**关键一：多模态预训练**

Gemini 预训练时：
    喂的数据本身就是多模态混合的
    （文本+图像+视频+音频交织的数据）

→ 模型从头学的是"多模态统一表示"
→ 不是先学文本再学图像

**关键二：token 化统一**

不同模态都转成"token"喂进模型：
    文本 → 文本token
    图像 → 图块patch token（把图切成小块）
    视频 → 视频帧的patch token
    音频 → 音频片段token

→ 所有模态变成"统一格式的token序列"
→ 一个模型处理这个序列
→ 内部用统一的transformer

**关键三：模态间共享参数**

Gemini 内部：
    文本/图像/视频/音频用同一套transformer参数
    → 不是文本塔用参数A、图像塔用参数B
    → 是所有模态共享同一套参数
    → 所以天然在"同一表示空间"

用类比帮你理解

传统双塔（CLIP）：
    像两个翻译官
    - 一个只会翻译文本
    - 一个只会翻译图像
    - 两人靠"对讲机"（对比学习）对齐

Gemini（原生）：
    像一个全能翻译官
    - 文本/图像/视频/音频都懂
    - 用同一个大脑处理
    - 天然理解它们的关系

**三、为什么这个能力对 Embedding 重要**

Gemini 已"懂"多模态语义
→ Gemini Embedding 2 不用从头训多模态能力
→ 只需"把Gemini的表示能力导向嵌入任务"
→ 用对比学习微调，让输出向量适合检索/相似度

→ 站在巨人肩膀上
→ 简化训练（不用从零学多模态）

对比 E5/LLM2Vec：
E5/LLM2Vec：
    用文本 LLM（Mistral）
    → 只懂文本
    → 做不了多模态

Gemini Embedding 2：
    用 Gemini（多模态 LLM）
    → 已懂多模态
    → 直接做多模态嵌入

**四、读这篇你需要记住的（精简版）**

就三句话：
1. Gemini 是原生多模态大模型——一个模型统一处理文本+图像+视频+音频
2. 它内部统一token化 + 共享参数——所以天然跨模态可比
3. Gemini Embedding 2 借用这个能力——用对比学习把 Gemini 改造成嵌入模型

有了这三句，读 Gemini Embedding 2 的方法/实验不会卡。

**五、什么时候需要深究**

只有以下情况才需要深究 Gemini 内部：
- 你要复现 Gemini Embedding 2（不可能，Gemini 闭源）
- 你要设计自己的多模态嵌入模型
- 你研究多模态架构本身

读论文做分享——上面三句话够了。

**六、一句话总结**


> 对Gemini多模态能力，你只需三句话概念就够读这篇：①Gemini是原生多模态大模型，一个模型统一处理文本+图像+视频+音频；②它
> 内部通过统一token化(各模态都转成token序列)+模态间共享同一套transformer参数，实现天然跨模态可比(不是双塔拼装)；③Gemin
> i Embedding 2借用这个已具备的多模态能力，用对比学习微调把Gemini改造成嵌入模型——站在巨人肩膀上不用从头训多模态。实现
> 机制简化讲三个关键：多模态预训练(喂混合多模态数据从头学统一表示)、token化统一(文本token/图像patch
> token/视频帧token/音频片段token都成统一序列)、模态间共享参数(同一套transformer处理所有模态)。类比：传统双塔像两个翻
> 译官靠对讲机对齐，Gemini像一个全能翻译官用同一大脑处理。不需深究Gemini内部(架构层数/注意力细节/数据配比)——除非要复现
> 或设计自己的多模态嵌入模型。对比E5/LLM2Vec用文本LLM只懂文本做不了多模态，Gemini Embedding
> 2用Gemini已懂多模态直接做。

### Q4：Gemini的多模态能力，是将不同模态的数据先转换成token，然后拼接在一起，输入模型吗？这是有监督还是无监督？
你的理解部分正确。我精确讲清两个点：拼接方式，和监督/无监督。

**一、是不是"拼接在一起"——部分对，但有细节**

对的部分：都转成 token 喂进同一个模型

文本 → 文本 token
图像 → patch token（图切成小块，每块一个 token）
视频 → 帧的 patch token
音频 → 音频片段 token

→ 所有模态都变成 token 序列
→ 喂进同一个 transformer

这部分你理解对——统一成 token 进同一模型。

需要修正的细节：不是简单"拼接"，是"交错（interleaved）"

回忆 Gemini Embedding 2 摘要那句：


> "arbitrary combinations of interleaved inputs across all these modalities"


关键词：interleaved（交错）——这是多模态的关键，比"拼接"更精细。

简单拼接 vs 交错

简单拼接（你想的）：
[所有文本token] + [所有图像token] + [所有音频token]
文本在前，图像在中，音频在后，各自成块
→ 模态间边界硬切
→ 不自然

交错（实际的）：
[文本token1, 文本token2, 图像patch1, 文本token3, 图像patch2, 音频token1, ...]
文本和图像和音频按"真实文档结构"交织
→ 像真实多模态文档（图文混排）
→ 模态间自然过渡

为什么要交错

真实多模态数据本来就是交错的：
    网页：文字-图片-文字-图片（图文混排）
    视频：画面-字幕-画面-声音（多模态交织）
    PPT：标题-图片-说明-图片

→ 模型见过交错数据
→ 学会"理解模态间的关系"
→ 不是把每个模态独立处理

类比：
- 拼接 = 把一本书的文字和插图分别堆在一起（丢掉位置关系）
- 交错 = 保持书的"文图混排"原貌（保留位置关系）

所以更准确的说法

不同模态转成 token 后：
    不是简单拼接
    而是按真实文档结构"交错排列"
    喂进同一个模型
    → 保留模态间的位置/顺序关系

**二、是有监督还是无监督——两者都有，分阶段**

这是个好问题。Gemini 的多模态能力不是单一监督方式，而是分阶段、混合监督。

阶段一：预训练（自监督为主）

Gemini 预训练：
    目标：预测下一个 token（自回归）

    数据：海量多模态混合数据（网页/视频/音频/图像/代码）
    → 这些数据"本身存在"（无人工标注）
    → 用"预测下一个token"自监督学习

类似 BERT 的 MLM、GPT 的自回归——
    数据没人工标，但"下一个token"是个自动生成的目标
    → 自监督（self-supervised）

回忆我们读 SBERT 时讨论的"自监督"：


> "语料本身没有标签（人没标），但模型可以从语料中自动造出标签"


Gemini 预训练就是这个套路——自监督（预测下一个 token 这个标签是自动的）。

阶段二：多模态对齐预训练（有监督配对）

要让不同模态"对齐"到统一空间：
    用配对数据（如图文对、视频文本对）

    例：
      (图片:猫的图, 文本:"一只猫")
      → 这是有标注的配对数据
      → 用对比学习拉近图文

→ 这部分是有监督（用了配对标注）

阶段三：指令微调 + 人类反馈（有监督）

让 Gemini 听指令、表现好：
    指令微调（instruction tuning）：人写指令-回答对
    人类反馈强化学习（RLHF）：人评价模型输出

→ 这部分也是有监督（人工标注指令和偏好）

总结：Gemini 的训练混合监督

Gemini 多模态能力来自三阶段混合：

1. 自监督预训练（主体）：
     预测下一个token，海量多模态数据
     → 学语言/视觉/音频的基础理解

2. 有监督配对预训练：
     图文对/视频文本对等
     → 学跨模态对齐

3. 有监督指令微调+RLHF：
     人工指令和偏好
     → 学听指令、表现好

→ 主体是自监督（数据量大），配对和指令是有监督（精修）

**三、对比前面论文的监督方式**


| 论文 | 主要监督方式 |
|---|---|
| SBERT | 有监督（NLI 标注） |
| SimCSE | 无监督版（dropout）+ 有监督版（NLI） |
| E5 | 无监督（合成数据）+ 有监督（标注数据） |
| LLM2Vec | 无监督（Wiki + SimCSE）+ 有监督（公开数据） |
| Gemini（骨干本身） | 自监督预训练 + 有监督配对 + 指令微调 |
| Gemini Embedding 2（本文） | 大规模对比学习（多任务多阶段） ← 待原文详述 |


关键认知：Gemini 骨干本身已是"混合监督训出的多模态模型"，Gemini Embedding 2 在这基础上再做对比学习微调做嵌入。

**四、回到你两个问题**

**问题一：拼接方式**


> 部分对——确实都转成token进同一模型，但不是简单拼接，是"交错(interleaved)"按真实文档结构排列，保留模态间位置关系。


**问题二：监督方式**


> 混合监督——Gemini多模态能力来自三阶段：①自监督预训练(主体，预测下一个token)②有监督配对预训练(图文对等跨模态对齐)③有监
> 督指令微调+RLHF(听指令)。主体自监督数据量大，配对和指令是有监督精修。


**五、一句话总结**


> 拼接方式：部分对——不同模态都转成token(文本token/图像patch token/视频帧token/音频片段token)进同一transformer，但不是
> 简单拼接而是"交错(interleaved)"按真实文档结构排列(图文混排保留位置关系)，比拼接更精细——摘要强调interleaved
> inputs。监督方式：混合监督三阶段——①自监督预训练(主体，预测下一个token，海量多模态数据，类似BERT的MLM/GPT自回归，数据
> 无人工标注但"下一个token"是自动标签)②有监督配对预训练(图文对/视频文本对等，跨模态对齐)③有监督指令微调+RLHF(人工指令
> 和偏好)。主体自监督数据量大，配对和指令有监督精修。对比前面论文：SBERT有监督NLI/SimCSE无监督dropout+有监督NLI/E5合成
> +标注/LLM2Vec无监督Wiki+SimCSE+有监督公开数据，Gemini骨干本身已是混合监督训出的多模态模型，Gemini Embedding
> 2在这基础上再做大规模对比学习(多任务多阶段)微调做嵌入——原文方法节会详述。


## 1. introduction部分
### Q1：先阅读原文帮助我理解
拿到 Gemini Embedding 2 引言全文了，含 Figure 1 概念图。我逐段解读，重点把"原生多模态 vs 双塔"和"交错输入价值"讲清。

引言段 1：多模态嵌入的需求（原文）

核心动机


> "Embedding models provide dense vector representations capturing semantic information that is crucial for adaptation
> in a wide range of downstream tasks."


起点：嵌入模型产出稠密向量，捕获语义，服务下游任务——和前面四篇一致。


> "With foundational models being natively multimodal and powered with exceptionally growing capabilities, it is
> important to ensure embedding models capture semantic information within and across all modalities in a coherent
> manner."


关键转折：
- 基础模型已原生多模态（Gemini 等能处理多模态）
- 嵌入模型要跟上——必须"在所有模态内和跨模态一致地"捕获语义

对比前面：
- SBERT/SimCSE/E5/LLM2Vec：嵌入模型还停留在纯文本
- Gemini Embedding 2：嵌入模型要进入多模态时代

应用场景（原文）


> "Such general-purpose embedding models will also enhance the performance across a broad spectrum of applications
> like video recommendations and document search which are rich in information across different modalities but since
> the contained modalities are not inherently homogenous, they can benefit from having rich semantic information from
> across all modalities."


关键应用：
- 视频推荐（含画面+音频+字幕，多模态）
- 文档搜索（图文混排文档）

痛点：
这些场景"信息跨多模态"但"模态不天然同质"
→ 需要能统一处理多模态的嵌入
→ 把多模态信息统一到向量里

引言段 2：已有方法的局限（原文核心，对比双塔）

已有多模态嵌入方法


> "Existing multimodal embedding models like CLIP, ALIGN, SigLIP 2, CoCa embed heterogenous modalities by using paired
> cross-modal data and training modality-specific encoders to encode them into a unified vector space."


已有方法（CLIP/ALIGN/SigLIP 2/CoCa）的做法：
1. 用配对的跨模态数据（如图文对）
2. 训模态专属编码器（modality-specific encoders）——每个模态一个塔
3. 编码到统一向量空间

这就是"双塔方案"——我们前面背景讲过的 CLIP 思路。

关键批评：late-fusion（晚融合）


> "This late-fusion approach results in good unimodal and cross-modal capabilities but has a key limitation in
> handling mixed-modality inputs and lacks richness since it does not utilize interactions between modalities."


late-fusion（晚融合）的局限：

优点（原文承认）：
- unimodal（单模态）能力强
- cross-modal（跨模态）能力也行

缺点（原文核心批判）：
1. 处理混合模态输入差（mixed-modality inputs）
2. 缺乏丰富性（lacks richness）——因为不利用模态间交互

late-fusion 为什么有这些局限（机制讲清）

双塔晚融合（CLIP 等）：
    文本 → 文本塔 → 文本向量
    图像 → 图像塔 → 图像向量
    → 两个向量最后才"融合"（算相似度）
    → 文本塔处理时看不到图像
    → 图像塔处理时看不到文本
    → 模态间"没有交互"

问题：
    纯文本：文本塔单独处理 → OK
    纯图像：图像塔单独处理 → OK
    文本找图像：两塔各出向量算距离 → 还行
    但"图文混排文档"（一个文档里图文交织）：
      → 文本塔只处理文字部分，看不到同文档的图
      → 图像塔只处理图，看不到同文档的文字
      → 丢失"图文在文档里的关系"
      → 表示不丰富

多模态大模型带来的可能（原文转折）


> "With advances in Multimodal Large Language Models (MLLMs), it is now possible to achieve semantically richer
> embeddings enabled by the deep fusion of cross-modal interactions."


关键转折：
- 多模态大模型（MLLM，如 Gemini）进步
- 现在可以用"深度融合跨模态交互"实现语义更丰富的嵌入

深度融合 vs 晚融合：
晚融合（双塔）：模态各自处理后最后融合
深度融合（原生）：模态在模型内部早期就交互
→ 深度融合能捕获模态间交互
→ 嵌入更丰富

这就是 Gemini Embedding 2 的核心卖点——用 Gemini 的深度融合能力，做比双塔更丰富的多模态嵌入。

引言段 3：Gemini Embedding 2 方法（原文核心）

方法定位


> "we introduce a generalizable multimodal embedding model that embeds video, audio, image, text modalities, and any
> arbitrary combination thereof into a single representation space."


三个要点：
1. 可泛化的多模态嵌入模型
2. 四种模态：video/audio/image/text + 任意组合
3. 单一表示空间

训练方法


> "The multimodal Gemini Embedding 2 is trained by leveraging Gemini's capabilities and utilizing multi-task training
> with a diverse set of tasks resulting in a model that captures various interactions between modalities."


三个关键：
1. leverage Gemini's capabilities——用 Gemini 多模态能力
2. multi-task training——多任务训练
3. diverse set of tasks——多样化任务
4. 结果：捕获模态间各种交互（vs 双塔不交互）

Figure 1 概念图（原文）

输入：text/image/video/audio（及组合）
    ↓ Gemini Embedding 2 原生处理
单一统一高维向量空间（up to 3072 维）
    → 跨模态语义关系保留

关键：原生处理异构输入 → 映射到单一向量空间 → 跨模态语义关系保留。

应用场景（原文）


> "The curated set of tasks help the model generalize across a wide variety of enterprise use cases like document
> retrieval, video recommendation, audio-based search, and RAG applications."


企业级应用：
- 文档检索
- 视频推荐
- 音频搜索
- RAG

交错输入的价值（原文，重要）


> "Crucially, enabling the model to handle interleaved sequences of images, text, and video facilitates complex, novel
> retrieval paradigms—such as zeroing in on specific temporal events in a video using combined visual and textual
> prompts."


关键能力：处理图/文/视频交错序列 → 支持复杂新检索范式。

具体例子（原文）：
"zeroing in on specific temporal events in a video
using combined visual and textual prompts"

= 用"视觉+文本组合提示"定位视频里的特定时间事件

例：
    给"红色汽车"+ "碰撞"（文本提示）
    → 在视频里定位"红色汽车碰撞"的时间段
    → 需要同时理解视觉（红色汽车）和文本（碰撞）
    → 交错输入让这成为可能

→ 这是双塔做不到的——双塔没法处理"图文组合提示找视频片段"。

原生多模态 > 文本替代方案（原文，重要对比）


> "Using Gemini's capabilities we also show that native audio understanding and native multimodal understanding
> outperforms text-based alternatives like ASR or captioning."


关键对比：原生多模态理解 > 文本替代方案

文本替代方案是什么：
ASR（自动语音识别）：
    音频 → 转成文本 → 用文本嵌入
    → 丢失音频的语气/情感/环境声

captioning（图像描述）：
    图像 → 转成文本描述 → 用文本嵌入
    → 丢失图像的视觉细节

→ 这些是"用文本绕路"处理多模态
→ 信息有损

原生多模态：
音频 → 直接编码（不转文本）
图像 → 直接编码（不转文本）
→ 保留模态特有信息
→ 比文本替代方案强

这是 Gemini Embedding 2 的核心优势——原生处理多模态，不绕文本，信息无损。

引言段 4：评测结果（原文）

评测范围


> "We evaluate comprehensively on a wide variety of benchmarks, both academic-focused and enterprise-focused."


两类 benchmark：
- 学术导向
- 企业导向

文本能力评测


> "For evaluating the text embedding capabilities, we rely on the Massive Multilingual Text Embedding Benchmark
> (MMTEB) which consists of multi-lingual tasks spanning key downstream embedding use cases like retrieval,
> clustering, classification, etc."


文本用 MMTEB（注意：是 MMTEB，比 MTEB 多一个 M = Massive Multilingual）——比前面 E5/LLM2Vec 用的 MTEB
更全面（多语言版）。


> "Gemini Embedding 2 achieves state-of-the-art performance on multilingual and code surpassing existing models on the
> leaderboard."


文本 SOTA：多语言 + 代码超现有模型——呼应摘要的 69.9（多语言）/84.0（代码）。

跨模态评测


> "We demonstrate strong numbers on a broad range of cross-modal retrieval benchmarks like MSCOCO, Flickr30k, and
> MSR-VTT."


跨模态 benchmark：
- MSCOCO（图文检索）
- Flickr30k（图文检索）
- MSR-VTT（视频文本检索）

泛化能力


> "We also demonstrate the model's ability to generalize to most multimodal retrieval tasks in general as well as
> specialized domains."


泛化：通用多模态检索 + 专业领域（呼应摘要的天文/生物/美术/烹饪）。

引言整体逻辑

1. 多模态嵌入需求：
     - 基础模型已原生多模态，嵌入模型要跟上
     - 应用：视频推荐/文档搜索（多模态信息）

2. 已有方法局限（双塔晚融合）：
     - CLIP/ALIGN/SigLIP 2/CoCa：模态专属编码器+配对数据
     - late-fusion：单模态/跨模态OK，但混合模态差、缺交互
     - 深融合（MLLM）能实现更丰富嵌入

3. Gemini Embedding 2 方法：
     - 原生多模态：四模态+任意组合→单一空间
     - 借Gemini能力+多任务训练
     - 交错输入支持复杂检索（如视觉+文本定位视频事件）
     - 原生多模态>文本替代(ASR/captioning)

4. 评测：
     - 文本用MMTEB（多语言版）→多语言/代码SOTA
     - 跨模态MSCOCO/Flickr30k/MSR-VTT
     - 通用+专业领域泛化

引言核心信息（对齐前面讨论）


| 前面讨论的概念 | 引言落地 |
|---|---|
| native multimodal vs 双塔 | 段2批判CLIP等late-fusion |
| 深度融合 vs 晚融合 | 段2转折：MLLM深融合更丰富 |
| 交错输入 | 段3：图文视频交错支持复杂检索 |
| 用 Gemini 能力 | 段3：leverage Gemini's capabilities |
| 多任务多阶段 | 段3：multi-task training |
| 四模态 | 段3：video/audio/image/text |
| 原生 > 文本替代 | 段3：native > ASR/captioning |
| 评测多模态 | 段4：MSCOCO/Flickr30k/MSR-VTT |
| 评测文本 | 段4：MMTEB多语言/代码SOTA |


三个关键认知（引言传达）

**认知一：双塔晚融合的局限是核心动机**

CLIP等双塔：模态各自处理后晚融合
→ 单模态OK，但混合模态差、缺模态间交互
→ 这是Gemini Embedding 2要解决的

**认知二：交错输入支持新检索范式**

图文视频交错输入
→ 能"用视觉+文本组合提示定位视频事件"
→ 双塔做不到（没法处理组合提示）
→ 这是原生多模态的独特价值

**认知三：原生 > 文本替代**

ASR/captioning：把多模态转文本再嵌入（信息有损）
原生多模态：直接编码多模态（信息无损）

→ Gemini Embedding 2 原生处理，强于文本绕路方案

**一句话总结引言**


> Gemini Embedding 2引言：基础模型已原生多模态，嵌入模型要跟上(对比SBERT/SimCSE/E5/LLM2Vec纯文本)。已有方法局限——CLIP/
> ALIGN/SigLIP2/CoCa用双塔晚融合(模态专属编码器+配对数据)：单模态/跨模态OK但混合模态差、缺模态间交互(因各塔处理时看不
> 到其他模态)。MLLM深融合可实现更丰富嵌入。提出Gemini Embedding 2：原生多模态嵌入video/audio/image/text+任意组合→单一
> 空间，借Gemini能力+多任务训练捕获模态间交互。交错输入支持复杂新检索范式(如视觉+文本组合提示定位视频特定时间事件)。原
> 生多模态>文本替代(ASR转文本/captioning图像描述都有信息损)。评测：文本用MMTEB(大规模多语言版，比MTEB更全)→多语言/代码
> SOTA；跨模态MSCOCO/Flickr30k/MSR-VTT；通用+专业领域泛化。三关键认知：①双塔晚融合局限是核心动机(混合模态差缺交互)②交
> 错输入支持新检索范式(组合提示定位视频事件)③原生>文本替代(信息无损)。对比前面四篇纯文本：Gemini Embedding
> 2是多模态+原生+工业级SOTA系统。


## 2. related work部分
### Q1：先阅读原文帮助我理解
拿到相关工作全文了。下面压缩总结，重点抓两条脉络和与前面论文的关联。

第 2 节相关工作在讲什么——两条脉络

相关工作分两个主题，Gemini Embedding 2 在每个脉络里标了自己的位置。

脉络一：LLM as Text Embedders（LLM 当文本嵌入器）

演进脉络（原文）：


> "The paradigm of text embedding models has matured from relying on purely encoder-only architectures (e.g., BERT,
> RoBERTa) to utilizing decoder-only or massive LLM backbones."


文本嵌入的范式演进：
encoder-only（BERT/RoBERTa）
    → decoder-only / 大规模 LLM 骨干

→ 这正是我们前面读的演进：SBERT/SimCSE（encoder）→ E5/LLM2Vec（decoder LLM）。

代表方法（原文列出）：
- BGE 系列、E5：instruction-tuned 表示，用任务前缀统一多种下游任务（检索/聚类/分类）到一个模型——就是我们读 E5 时讲的
instruction 思想。
- Gecko：两步蒸馏，用大 LLM 老师训轻量高效检索器。
- NV-Embed：decoder-only LLM + instruction-tuned 对比学习 + 合成数据，MMTEB 榜单强。
- Gemini Embedding（v1）：用合成数据 + Gemini 强多语言泛化，MMTEB SOTA。

关键认知：这里提到的 E5、BGE 等都是我们读过或讨论过的——印证文本嵌入的范式演进。

脉络二：Evolution of Multimodal Embedders（多模态嵌入器演进）

早期范式（原文）：


> "Early multimodal embedding paradigms, exemplified by dual-tower models like CLIP and ALIGN, were limited by their
> reliance on narrow contrastive learning objectives over simple image–text pairs."


早期：双塔模型（CLIP/ALIGN）：
- 局限1：narrow contrastive learning objectives（对比学习目标窄）
- 局限2：simple image-text pairs（只用简单图文对）

现代趋势（原文）：


> "Today, the field is gravitating towards multimodal architectures capable of mapping text, code, images, structured
> documents, audio, and video into a single, unified, continuous semantic space."


现代：统一多模态架构——把文本/代码/图像/结构化文档/音频/视频映射到单一统一连续语义空间。


> "Embedding models are trained by extending existing MLLMs for retrieval via multi-stage contrastive training thereby
> enabling excellent cross-modal retrieval capabilities."


训练方式：扩展已有 MLLM（多模态大模型）做检索，用多阶段对比训练。

SAIL-Embedding [19]：content-aware progressive training——内容感知渐进训练，映射多模态表示。

Gemini Embedding 2 的定位（原文核心一句）


> "they predominantly address these axes in isolation. Gemini Embedding 2 unifies these capabilities into a single
> model that spans a breadth of use cases across which the model can be used out-of-the-box."


关键定位：已有方法孤立地处理这些维度（蒸馏/LLM骨干适配/企业应用），Gemini Embedding 2
把这些能力统一到一个模型，覆盖广范围用例，开箱即用。

这是 Gemini Embedding 2 的核心差异化：
- 别人：单维度优化（要么蒸馏，要么LLM骨干，要么企业应用）
- Gemini Embedding 2：多维度统一到一个模型

第 2 节整体逻辑

脉络一（文本嵌入演进）：
    encoder BERT/RoBERTa → decoder/massive LLM 骨干
    代表：BGE/E5（instruction统一）、Gecko（蒸馏）、NV-Embed（合成数据）、Gemini Embedding v1（SOTA）

脉络二（多模态嵌入演进）：
    早期：CLIP/ALIGN双塔（对比目标窄、只用图文对）
    现代：统一多模态架构（文本/代码/图像/文档/音频/视频→单一空间）
    训练：扩展MLLM + 多阶段对比
    代表：SAIL-Embedding（内容感知渐进训练）

Gemini Embedding 2 定位：
    别人孤立处理各维度（蒸馏/LLM适配/企业应用）
    Gemini Embedding 2 统一这些能力到一个模型，开箱即用

跳读建议

- 具体方法引文（Gecko/NV-Embed/SAIL-Embedding 等细节）→ 跳过
- 两条脉络的划分 + Gemini Embedding 2 的定位→ 记住
- E5/BGE/CLIP/ALIGN 等你已熟悉 → 不用重读

第 2 节核心信息（对齐前面讨论）


| 前面讨论的概念 | 相关工作落地 |
|---|---|
| 文本嵌入范式演进（encoder→decoder LLM） | 脉络一明确 |
| E5/BGE 的 instruction 思想 | 脉络一提到 |
| 双塔 CLIP/ALIGN 的局限 | 脉络二（对比目标窄、只用图文对） |
| 多阶段对比训练 | 脉络二 |
| 原生多模态 vs 双塔 | 引言讲过，相关工作再确认 |
| Gemini Embedding 2 统一能力 | 定位句 |


三个关键认知（相关工作传达）

**认知一：文本嵌入已成熟到 LLM 骨干时代**

encoder BERT/RoBERTa（SBERT/SimCSE）
    → decoder LLM（E5/LLM2Vec）
    → 已成熟

**认知二：多模态从双塔走向统一架构**

CLIP/ALIGN双塔（对比窄、图文对简单）
    → 统一多模态架构（所有模态→单一空间）
    → 现代趋势

**认知三：Gemini Embedding 2 的差异化是"统一"**

别人：孤立优化某维度
Gemini Embedding 2：多维度统一到一个模型
→ 开箱即用覆盖广

**一句话总结第 2 节**


> Gemini Embedding 2相关工作非重点，两条脉络+定位。脉络一（LLM as Text
> Embedders）：文本嵌入范式从encoder-only(BERT/RoBERTa)成熟到decoder-only/大规模LLM骨干；代表BGE/E5(instruction统一任
> 务)、Gecko(两步蒸馏)、NV-Embed(合成数据MMTEB强)、Gemini Embedding v1(合成数据多语言SOTA)。脉络二（多模态嵌入演进）：
> 早期CLIP/ALIGN双塔(对比学习目标窄、只用简单图文对)→现代统一多模态架构(文本/代码/图像/文档/音频/视频→单一连续语义空间
> )，训练用扩展MLLM+多阶段对比；代表SAIL-Embedding(内容感知渐进训练)。Gemini Embedding
> 2定位：已有方法孤立处理各维度(蒸馏/LLM骨干适配/企业应用)，Gemini Embedding
> 2统一这些能力到一个模型开箱即用覆盖广范围用例。三认知：①文本嵌入已成熟到LLM骨干时代(encoder→decoder
> LLM)②多模态从双塔走向统一架构③Gemini Embedding 2差异化是"多维度统一到一个模型"。


## 3. multimodal Gemini embedding部分
### Q1：先阅读原文帮助我理解
拿到第 3 节方法全文了，含 3.1 架构、3.2 目标函数、3.3 训练配方。我逐段解读，重点把"架构如何用 Gemini"、"NCE
损失细节"、"多阶段训练配方"讲清。

3.1 模型架构（原文）

核心定位


> "The Gemini Embedding 2 model is built to create holistic representations of inputs of different modalities and of
> inputs that combine such modalities."


目标：为不同模态及组合输入构建整体表示——服务检索/聚类/分类/排序。

关键设计：用 Gemini 初始化


> "Gemini Embedding 2 leverages the multimodal and cross-modal power of Gemini to build such representations. The
> embedding model is initialized from Gemini and further fine-tuned with task-specific, modality-specific, and
> cross-modality training."


三个关键：
1. 借 Gemini 的多模态+跨模态能力
2. 从 Gemini 初始化（不是从头训）
3. 再用 task/modality/cross-modality 训练微调


> "initializing Gemini Embedding 2 from Gemini can be understood as the 'pre-training' stage of the embedding model."


重要认知：
Gemini 本身 = "预训练阶段"
    → Gemini 已在海量多模态数据上预训练
    → 已有"广博知识"
    → Gemini Embedding 2 继承这个知识当起点

对比 LLM2Vec：
- LLM2Vec：用 decoder LLM（Mistral）+ 三步法改造（Bi+MNTP+SimCSE）
- Gemini Embedding 2：直接用 Gemini 初始化——因为 Gemini 已是多模态，不用从文本 LLM 改造

不同模态的 token 化（重要）


> "different modalities require different steps to convert the raw format into a sequence of tokens. In Gemini
> Embedding 2 we leverage Gemini to do these types of data and format conversions."


关键：不同模态转 token 的方式不同（图像 patch、视频帧、音频片段等），Gemini Embedding 2 用 Gemini
自己做这个转换——能接受 Gemini 原生支持的格式。

架构三步（原文，含公式）

第 1 步：tokenize + transformer 编码

输入 T（L 个 token）
    ↓ M（transformer with bidirectional attention，从 Gemini 初始化）
T_embed = M(T) ∈ R^{L×d_M}
    （d_M 是 transformer 维度）

关键：用双向 attention 的 transformer（从 Gemini 初始化）——呼应 LLM2Vec 的双向化思想！Gemini Embedding 2 也用双向。

第 2 步：mean pooling

P_embed = P(T_embed) ∈ R^{d_M}
    （pooler P，原文用 mean pooling——沿序列轴平均）

关键：用 mean pooling——和 SBERT/LLM2Vec 一致（不用 E5 的 [EOS]）。原因：双向化后每个 token 看整句，mean 有意义。

第 3 步：线性投影到目标维度

E = f(P_embed) ∈ R^d
    （f 是随机初始化的线性投影，d 是输出维度，3072）

关键：最后用线性投影把维度调到 3072（摘要说的"up to 3072 dimensional vectors"）。

架构总结（公式化）

输入 T → tokenize
    ↓ M（双向transformer，从Gemini初始化）
T_embed（L个token向量）
    ↓ mean pooling（P）
P_embed（1个向量）
    ↓ 线性投影（f，随机初始化）
E（3072维最终嵌入）

3.2 训练目标（原文，含公式）

多任务多阶段的需求


> "The multimodal nature of Gemini Embedding 2 requires a multi-task and multi-stage type of training. This way
> different modalities can be trained in separate tasks."


关键：因为多模态，需要多任务+多阶段——不同模态在不同任务里训练。任务类型：
- single-modality（单模态）
- multimodal（多模态）
- cross-modal（跨模态）

损失函数：NCE + in-batch negatives（原文）


> "the multimodal Gemini Embedding 2 model was trained with a noise-contrastive estimation (NCE) loss with in-batch
> negatives."


损失：NCE（噪声对比估计）+ in-batch negatives——继承 SimCSE/E5 的对比学习思想。

训练样本结构（原文）


> "a training example includes a query q_i, a positive target p+_i and (optionally) a hard negative target p−_i."


三元组：
- query q_i
- 正样本 p+_i
- hard negative p−_i（可选）

对比 E5：E5 也是 (query, positive, hard negative) 三元组——结构一致。

任务字符串（text-only 任务，原文）


> "In text-only training tasks, each example also has a prescribed task string t, for example 'question answering' or
> 'fact checking', describing the nature of the task."


关键：纯文本任务有任务字符串 t（如"question answering"、"fact checking"）——继承 E5 的 instruction 思想！


> "During training, we randomly drop off the task string t to augment the robustness of the model to different
> modality inputs where the task strings are not used."


关键设计：训练时随机丢弃任务字符串——增强鲁棒性（应对不用 task string 的多模态输入）。

嵌入公式（Eq.1，原文）

q_i = f(mean_pool(M(t ⊕ q_i)))     ← query 加 task string 前缀
p±_i = f(mean_pool(M(p±_i)))         ← 正/负样本不加 task string

⊕ 是拼接——query 拼上 task string 再编码（和 E5 的 instruction 前缀一样）。

对比 E5：
- E5：query 加 instruction 前缀，doc 不加——完全一致
- Gemini Embedding 2：query 加 task string，positive/negative 不加

损失公式（Eq.2，原文）

L = (1/B) Σ_i [ -log( exp(sim(q_i,p+_i)/τ) /
                      (exp(sim(q_i,p+_i)/τ) + exp(sim(q_i,p−_i)/τ) + Σ_j mask(i,j) exp(sim(q_i,p+_j)/τ)) ) ]

结构：
- 分子：query 和正样本相似度
- 分母：正样本 + hard negative + in-batch negatives（带 mask）

对比 SimCSE/E5 的 InfoNCE：结构一致——继承对比学习。

mask 项（Eq.3，原文，重要细节）

mask(i, j) = 0 if q_i = q_j or p+_i = p+_j
             = 1 otherwise

作用：当 batch 内有重复的 query 或正样本时，屏蔽掉（不当负样本）。


> "This masking term is particularly relevant for classification tasks, where the number of targets (labels) is
> small."


为什么分类任务重要：分类任务标签少，batch 内容易出现相同标签的正样本，不屏蔽会误当负样本。

MRL 多维度支持（重要，呼应 Matryoshka）


> "In order to support different dimensions of embeddings with a single model, we adapt the above loss using MRL into
> k separate losses across k overlapping sub-dimensions of the embedding dimensions (e.g. multi-loss training with one
> loss for the first 768 embedding dimensions, another for the first 1,536 dimensions, and so on)."


关键：用 **MRL（Matryoshka Representation Learning）**支持多维度——
- 一个模型，多个维度（768/1536/3072）
- 每个子维度一个 loss
- 多 loss 训练


> "Gemini Embedding 2 provides d=3,072 dimensional embeddings, with the MRL support optimized for 768 and 1,536
> dimensions."


具体：3072 维主，MRL 优化 768 和 1536 子维度。

这是 Matryoshka 的应用——我们目录里有 Matryoshka 论文（E5 局限二指向它）。Gemini Embedding 2 直接用 MRL
支持灵活维度（解决 E5 的高维存储问题）。

3.3 训练配方（原文，多阶段）


> "We adopt the multi-stage training from previous models like Gecko and Gemini Embedding."


继承 Gecko/Gemini Embedding v1 的多阶段训练。

阶段一：Pre-Fine-Tuning（PFT，预微调）


> "To adapt the parameters in the model from auto-regressive generation to encoding, this stage uses as training a
> large number of potentially noisy query–target pairs in a multi-task setup."


目的：从自回归生成适配到编码——这步和 LLM2Vec 的 MNTP 类似！都是让模型从"生成"过渡到"编码"。

训练数据：
- 大量可能有噪声的 query-target 对
- 多任务设置


> "we find it beneficial to use large batch sizes which provide more stable gradients, mitigating the impact of the
> noisy inputs."


关键：大 batch——提供稳定梯度，缓解噪声数据影响。


> "During this stage, only image, text and code tasks are used in our multi-task setup."


只用 image/text/code 三种任务（不含 audio/video）——PFT 阶段先打基础。

阶段二：Fine-Tuning（FT，微调）


> "The fine-tuning stage for this model is based on training with a large number of text, code, document, image,
> audio, and video tasks."


全模态：text/code/document/image/audio/video——FT 阶段覆盖所有模态。


> "Many, but not all, of the tasks in this fine-tuning include examples that contain query, target, and hard negative
> target triplets."


很多任务含 (query, target, hard negative) 三元组——继承 SimCSE/E5 的 hard negative 思想。


> "The alignment between modalities is based on training multiple single-modality batches as well as cross-modality
> ones."


模态对齐：通过单模态 batch + 跨模态 batch 训练——让不同模态对齐到统一空间。


> "balancing overall performance across all modalities was sensitive to hyper-parameters like sampling rates and batch
> sizes in the multi-task setup."


关键认知：多任务多模态训练，性能对超参敏感（sampling rates/batch sizes）——这是多模态训练的难点。

阶段三：Model Soup（模型汤）


> "To systematize the combination of different check..."


原文截断，但 "Model Soup" 是已知技术——多个模型权重的平均，提升泛化。

Model Soup 思想：
    训多个模型（不同超参/数据/种子）
    → 把权重平均
    → 比单个模型更稳定、泛化更好

第 3 节整体逻辑

3.1 架构：
     - 从Gemini初始化（继承多模态知识，相当于"预训练"）
     - 不同模态用Gemini原生token化
     - 三步：tokenize→M(双向transformer)→mean pool→线性投影(3072维)
     - 关键：双向attention(呼应LLM2Vec)+mean pool(呼应SBERT)

3.2 目标函数：
     - NCE损失+in-batch negatives(继承SimCSE/E5)
     - 三元组(query,正样本,hard negative)
     - text任务有task string(继承E5 instruction)，训练时随机丢弃增强鲁棒
     - query加task string前缀，正负样本不加(和E5一致)
     - mask项：屏蔽batch内重复query/正样本(分类任务重要)
     - MRL多维度支持(768/1536/3072)——用Matryoshka，解决E5高维存储问题

3.3 训练配方(多阶段)：
     - PFT预微调：自回归→编码适配(类LLM2Vec MNTP)，大batch稳梯度，只用image/text/code
     - FT微调：全模态(text/code/document/image/audio/video)，三元组+hard neg，单模态+跨模态batch对齐，对超参敏感
     - Model Soup：多模型权重平均提泛化

第 3 节核心信息（对齐前面讨论）


| 前面讨论的概念 | 第 3 节落地 |
|---|---|
| 用 Gemini 多模态能力 | 3.1 从 Gemini 初始化 |
| 双向 attention | 3.1 用双向 transformer（呼应 LLM2Vec） |
| mean pooling | 3.1 用 mean pool（呼应 SBERT/LLM2Vec，非 E5 的 [EOS]） |
| instruction/task string | 3.2 text 任务有 task string（继承 E5） |
| 三元组+hard negative | 3.2 继承 SimCSE/E5 |
| NCE 对比损失 | 3.2 继承 SimCSE |
| Matryoshka 维度 | 3.2 MRL 支持 768/1536/3072 |
| 多阶段训练 | 3.3 PFT+FT+Model Soup |
| 从生成到编码适配 | 3.3 PFT（类 LLM2Vec MNTP） |


三个关键认知

**认知一：架构融合各家之长**

Gemini骨干(多模态预训练) + 双向attention(LLM2Vec思想) + mean pooling(SBERT/LLM2Vec) + 线性投影(调维度)
→ 集前面方法之大成

**认知二：训练目标继承对比学习**

NCE + in-batch neg + hard neg + task string(E5 instruction)
→ 继承SimCSE/E5的对比学习+instruction思想
→ 但扩展到多模态

**认知三：多阶段训练解决多模态适配**

PFT(生成→编码适配，类LLM2Vec MNTP) → FT(全模态多任务对齐) → Model Soup(平均提泛化)
→ 三阶段应对多模态复杂训练

一个有意思的呼应

PFT 阶段"从自回归生成适配到编码" —— 这和 LLM2Vec 的 MNTP 目的几乎一样！
- LLM2Vec MNTP：让 decoder LLM 从单向/生成过渡到双向/编码
- Gemini Embedding 2 PFT：让 Gemini 从自回归生成适配到编码

→ 核心问题相通（生成模型→编码模型的适配），但 LLM2Vec 用 MNTP，Gemini Embedding 2 用"大 batch 噪声数据微调"。

**一句话总结第 3 节**


> Gemini Embedding 2第3节方法含3.1架构+3.2目标+3.3配方。3.1架构——从Gemini初始化(继承多模态知识，相当于"预训练")，不同
> 模态用Gemini原生token化，三步：tokenize→M(双向transformer从Gemini初始化，产出L个token向量)→mean
> pool(沿序列轴平均，因双向化每个token看整句mean有意义，呼应SBERT/LLM2Vec非E5的[EOS])→线性投影f(随机初始化，调到3072维
> )。3.2目标——NCE损失+in-batch negatives(继承SimCSE/E5)，三元组(query,正样本,hard negative)，text任务有task
> string(继承E5 instruction，如"question answering""fact checking")且训练随机丢弃增强鲁棒，query加task
> string前缀正负样本不加(和E5一致)，Eq.2损失分子=query正样本相似度分母=正样本+hard neg+in-batch
> neg(带mask)，mask项(Eq.3)屏蔽batch内重复query/正样本(分类任务重要因标签少)，MRL多维度支持(768/1536/3072)用Matryoshka
> 解决E5高维存储问题。3.3配方多阶段——PFT预微调(从自回归生成适配到编码，类LLM2Vec
> MNTP，大batch稳梯度缓解噪声，只用image/text/code)；FT微调(全模态text/code/document/image/audio/video，三元组+hard
> neg，单模态+跨模态batch对齐，对超参敏感)；Model
> Soup(多模型权重平均提泛化)。三认知：①架构融合各家(Gemini骨干+双向attention+mean
> pool+线性投影)②训练目标继承对比学习(NCE+hard neg+task
> string扩展到多模态)③多阶段解决多模态适配(PFT→FT→Soup)。有意思呼应：PFT"生成→编码适配"和LLM2Vec
> MNTP目的几乎一样，核心问题相通但方法不同。