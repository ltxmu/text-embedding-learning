"""建 FAISS 索引:读取 data/vectors.npy,加入 FAISS 索引并保存到 data/faiss.index。

关键点:
- 用 IndexFlatIP(内积索引)。因为上一步 embedding 已对向量做 L2 归一化,
  归一化向量的内积 = 余弦相似度,所以这里的"内积"实际就是余弦相似度。
- FAISS 索引只存向量,不存原文。原文仍在 chunks.json,两者靠下标对应:
  下标 i 的向量 <-> chunks[i]。下一步 search 靠这个关系取回原文。
- 保存到磁盘后,下次可直接 read_index 加载,不必重新 add。
"""
from pathlib import Path

import faiss
import numpy as np

# ---- 配置 ----
PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "vectors.npy"
INDEX_PATH = PROJECT_ROOT / "data" / "faiss.index"
DIM = 512   # bge-small-zh-v1.5 的向量维度


def main() -> None:
    # 1. 读取向量
    vectors = np.load(INPUT_PATH)
    print(f"读取向量: {INPUT_PATH}")
    print(f"  shape={vectors.shape}, dtype={vectors.dtype}")

    # 2. 防御性检查:维度和类型必须符合预期,否则 FAISS 会报错
    assert vectors.shape[1] == DIM, f"维度不符:期望 {DIM},实际 {vectors.shape[1]}"
    assert vectors.dtype == np.float32, f"类型不符:期望 float32,实际 {vectors.dtype}"

    # 3. 建索引并加入向量
    #    IndexFlatIP:精确内积索引,配归一化向量 = 余弦相似度检索
    index = faiss.IndexFlatIP(DIM)
    index.add(vectors)

    # 4. 保存到磁盘
    faiss.write_index(index, str(INDEX_PATH))

    # ---- 验证信息 ----
    print("\n" + "=" * 60)
    print(f"索引类型: IndexFlatIP(精确内积)")
    print(f"向量维度(index.d): {index.d}")
    print(f"索引中向量数(index.ntotal): {index.ntotal}(应与切片数 {vectors.shape[0]} 一致)")
    print(f"是否已训练(index.is_trained): {index.is_trained}(Flat 索引无需训练)")
    print(f"已保存到: {INDEX_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
