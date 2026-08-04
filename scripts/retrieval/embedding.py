"""向量化:读取 data/chunks.json,用 bge 模型将每个切片转为稠密向量,
保存到 data/vectors.npy 供下游 FAISS 索引脚本使用。

关键处理:
- normalize_embeddings=True:对向量做 L2 归一化,这样后续用内积(IP)索引
  就等价于余弦相似度,这也是 bge 官方推荐的检索用法
- astype("float32"):FAISS 硬性要求 float32,模型默认产出的类型需显式转换
"""
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

# ---- 配置 ----
PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "chunks.json"
OUTPUT_PATH = PROJECT_ROOT / "data" / "vectors.npy"
MODEL_NAME = "BAAI/bge-small-zh-v1.5"   # 512 维中文 embedding 模型


def main() -> None:
    # 1. 读取切片
    chunks = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
    print(f"读取切片: {len(chunks)} 个,来源 {INPUT_PATH}")

    # 2. 加载模型并向量化
    #    normalize_embeddings=True:向量归一化,配内积索引 = 余弦相似度
    model = SentenceTransformer(MODEL_NAME)
    vectors = model.encode(
        chunks,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    # 3. 转 float32(FAISS 要求),保存
    vectors = np.asarray(vectors, dtype="float32")
    np.save(OUTPUT_PATH, vectors)

    # ---- 验证信息 ----
    print("\n" + "=" * 60)
    print(f"向量 shape: {vectors.shape}")
    print(f"  - 第 1 维(切片数): {vectors.shape[0]},应与切片数 {len(chunks)} 一致")
    print(f"  - 第 2 维(向量维度): {vectors.shape[1]},bge-small-zh 为 512 维")
    print(f"数据类型: {vectors.dtype}(必须为 float32)")
    print(f"已保存到: {OUTPUT_PATH}")
    print("=" * 60)

    # ---- 切片间关联分析:建立向量检索的直觉 ----
    print("\n[切片间相似度分析]")
    show_similarity_matrix(chunks, vectors)
    show_top_neighbors(chunks, vectors)


def show_similarity_matrix(chunks: list[str], vectors: np.ndarray) -> None:
    """打印相似度热力图:相似度越高字符越浓,应呈现块状结构(同主题成块)。"""
    # 归一化后,内积 = 余弦相似度,直接矩阵相乘得到两两相似度
    sim = vectors @ vectors.T  # shape (N, N),对角线为 1.0(自相似)

    # 相似度 [0,1] 映射到 6 级 ASCII 字符(避免 Windows GBK 终端无法输出方块字符)
    levels = " .:-=+#"
    print(f"\n  相似度矩阵({len(chunks)}×{len(chunks)}),#=高相似 .=低相似:")
    print("  " + "".join(f"{i % 10}" for i in range(len(chunks))))
    for i, row in enumerate(sim):
        line = "".join(levels[min(int(s * 6), 5)] for s in row)
        print(f"  {line}  {i:02d}")

    print("\n  解读:理想情况下应看到 4 个深色对角块 ——")
    print("       每块对应一个主题,块内(同主题)相似度高,块间(跨主题)相似度低。")


def show_top_neighbors(chunks: list[str], vectors: np.ndarray) -> None:
    """对每个切片,列出与其最相似的 3 个邻居(含自身),看它亲近谁。"""
    sim = vectors @ vectors.T
    print(f"\n  每个切片的 top-3 邻居(下标:相似度):")
    for i in range(len(chunks)):
        # argsort 升序,取最后 3 个(最大的),再翻转成降序
        top3 = sim[i].argsort()[-3:][::-1]
        neighbors = "  ".join(f"{j}:{sim[i][j]:.2f}" for j in top3)
        snippet = chunks[i][:15].replace("\n", " ")
        print(f"  [{i:02d}] {snippet:<15} ← {neighbors}")


if __name__ == "__main__":
    main()
