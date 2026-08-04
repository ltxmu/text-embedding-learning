"""FAISS 检索:加载已建好的索引,对查询语句做向量化并检索,返回最相似的切片。

关键对齐点:
- query 的向量化必须与建索引时完全一致:同模型(BAAI/bge-small-zh-v1.5)、
  同样 normalize_embeddings=True。否则两套向量不在同一语义空间,分数无意义。
- index.search 返回 (下标, 分数),FAISS 只认下标;原文要靠 chunks 列表按下标取回。

下标↔主题对应(由 chunking 顺序决定):
  00-11  FAISS     12-21  Python     22-30  川菜     31-40  跑步
"""
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# ---- 配置 ----
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_PATH = PROJECT_ROOT / "data" / "chunks.json"
INDEX_PATH = PROJECT_ROOT / "data" / "faiss.index"
MODEL_NAME = "BAAI/bge-small-zh-v1.5"
TOP_K = 3

# 4 个查询对应 4 个主题,用来验证检索能否精准命中对应段落
QUERIES = [
    ("FAISS 用什么语言写的?", "FAISS"),        # 期望命中 FAISS 区(00-11)
    ("Python 代码块怎么表示?", "Python"),       # 期望命中 Python 区(12-21)
    ("川菜最标志性的调料是什么?", "川菜"),      # 期望命中 川菜 区(22-30)
    ("跑步落地用什么部位着地?", "跑步"),         # 期望命中 跑步 区(31-40)
]

# 下标区间 → 主题名,用于打印检索命中是否落在正确主题
THEME_RANGES = [
    (0, 11, "FAISS"),
    (12, 21, "Python"),
    (22, 30, "川菜"),
    (31, 40, "跑步"),
]


def theme_of(idx: int) -> str:
    """根据切片下标判断属于哪个主题。"""
    for lo, hi, name in THEME_RANGES:
        if lo <= idx <= hi:
            return name
    return "?"


def main() -> None:
    # 1. 加载原文映射 + FAISS 索引
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    index = faiss.read_index(str(INDEX_PATH))
    print(f"加载完成: {len(chunks)} 个切片,索引含 {index.ntotal} 条向量\n")

    # 2. 加载模型(与建索引时同一模型)
    model = SentenceTransformer(MODEL_NAME)

    # 3. 逐个查询检索
    for q, expected_theme in QUERIES:
        # 3.1 query 向量化:同模型、同归一化、float32
        q_vec = model.encode(
            [q], normalize_embeddings=True
        ).astype("float32")

        # 3.2 检索:返回 (下标, 分数)
        scores, indices = index.search(q_vec, k=TOP_K)

        # 3.3 打印结果
        hit_themes = [theme_of(i) for i in indices[0]]
        correct = hit_themes.count(expected_theme)
        print("=" * 70)
        print(f"查询: {q}")
        print(f"期望主题: {expected_theme}  实际命中主题: {hit_themes}  命中率: {correct}/{TOP_K}")
        for rank, (idx, sc) in enumerate(zip(indices[0], scores[0])):
            snippet = chunks[idx].replace("\n", " ")[:50]
            print(f"  TOP{rank + 1} [{idx:02d}|{theme_of(idx)}] score={sc:.4f}")
            print(f"        {snippet}")


if __name__ == "__main__":
    main()
