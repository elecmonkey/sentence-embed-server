from sentence_transformers import SentenceTransformer

# 测试句子
sentences = ["This is an example sentence", "Each sentence is converted", "这是一个中文句子"]

# 加载模型
print("Loading model...")
model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

# 生成嵌入
print("Generating embeddings...")
embeddings = model.encode(sentences)

print("\nSentence embeddings shape:", embeddings.shape)
print("\nFirst embedding (first 10 values):")
print(embeddings[0][:10])
print("\nModel test successful!")
