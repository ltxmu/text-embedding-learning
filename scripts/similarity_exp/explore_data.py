from datasets import load_dataset

# 加载 LCQMC 验证集（数据量比训练集小，适合快速练习）
dataset = load_dataset("C-MTEB/LCQMC", split="validation")

print("数据集大小:", len(dataset))
print("字段:", dataset.column_names)
print("\n前5条样本:")
for item in dataset.select(range(5)):
    print(item)
