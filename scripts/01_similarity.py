from sentence_transformers import SentenceTransformer, util


def main():
    # 首次运行会自动下载模型（约100MB），之后会用本地缓存，不会重复下载
    model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

    sentences = ["我喜欢吃苹果", "苹果是我最爱的水果", "今天天气不错"]
    embeddings = model.encode(sentences)

    print("向量维度:", embeddings.shape)  # 应该是 (3, 512)

    sim_1_2 = util.cos_sim(embeddings[0], embeddings[1]).item()
    sim_1_3 = util.cos_sim(embeddings[0], embeddings[2]).item()

    print(f"'{sentences[0]}' 与 '{sentences[1]}' 相似度: {sim_1_2:.4f}")
    print(f"'{sentences[0]}' 与 '{sentences[2]}' 相似度: {sim_1_3:.4f}")


if __name__ == "__main__":
    main()
