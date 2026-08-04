"""文本切片:读取 data/sample.md,按固定字符数切片并保留重叠区,
输出到 data/chunks.json 供下游 embedding 脚本使用。

切片策略(最朴素的固定长度 + 重叠):
- 每个切片固定 CHUNK_SIZE 个字符
- 相邻切片在末尾/开头保留 OVERLAP 个字符的重叠区,防止关键句被腰斩
- markdown 的 # 标题符号被剥离,标题文字本身保留(有语义价值)
"""
import json
from pathlib import Path

# ---- 配置 ----
# 脚本位于 scripts/retrieval/chunking.py,向上两级到项目根
PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "sample.md"
OUTPUT_PATH = PROJECT_ROOT / "data" / "chunks.json"

CHUNK_SIZE = 80      # 每个切片的字符数(embedding 模型 512 token 上限内留足余量)
OVERLAP = 20         # 相邻切片的重叠字符数


def read_markdown(path: Path) -> str:
    """读取 md 文件,剥离行首的 # 标记符号,保留标题文字。"""
    text = path.read_text(encoding="utf-8")
    cleaned_lines = []
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("#"):
            # 去掉 # 及其后的空格,保留标题文字本身
            stripped = stripped.lstrip("#").lstrip()
        cleaned_lines.append(stripped)
    return "\n".join(cleaned_lines)


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """按固定字符数切片,相邻片段保留重叠区。"""
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        chunks.append(text[start:end])
        if end >= n:            # 已处理到末尾,结束
            break
        start = end - overlap  # 退回 overlap 个字符,与下一段形成重叠
    return chunks


def main() -> None:
    text = read_markdown(INPUT_PATH)
    chunks = chunk_text(text)

    print(f"输入文件: {INPUT_PATH}")
    print(f"原文长度: {len(text)} 字符")
    print(f"切片配置: size={CHUNK_SIZE}, overlap={OVERLAP}")
    print(f"切片数量: {len(chunks)} 个\n")
    print("-" * 60)
    for i, c in enumerate(chunks):
        print(f"[{i:02d}] {c}")
    print("-" * 60)

    OUTPUT_PATH.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n切片已保存到: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
