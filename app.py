from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from typing import List
import uvicorn

app = FastAPI(title="Sentence Embedding API", version="1.0")

print("Loading model...")
model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
print("Model loaded successfully!")

# 定义请求和响应的数据模型
class SentenceRequest(BaseModel):
    sentences: List[str]

class EmbeddingResponse(BaseModel):
    embeddings: List[List[float]]
    dimension: int
    count: int

@app.get("/")
async def root():
    """根路径，返回服务信息"""
    return {
        "service": "Sentence Embedding API",
        "model": "paraphrase-multilingual-MiniLM-L12-v2",
        "version": "1.0",
        "embedding_dimension": 384
    }

@app.post("/embed", response_model=EmbeddingResponse)
async def create_embeddings(request: SentenceRequest):
    """
    将句子列表转换为嵌入向量

    参数:
        sentences: 字符串列表

    返回:
        embeddings: 嵌入向量列表
        dimension: 向量维度
        count: 句子数量
    """
    # 验证输入参数
    if not request.sentences:
        raise HTTPException(status_code=400, detail="Sentences list cannot be empty")
    
    # 检查是否有空字符串
    if any(not sentence.strip() for sentence in request.sentences):
        raise HTTPException(status_code=400, detail="Sentences cannot be empty or contain only whitespace")
    
    try:
        # 生成嵌入向量
        embeddings = model.encode(request.sentences)

        # 转换为列表格式
        embeddings_list = embeddings.tolist()

        return {
            "embeddings": embeddings_list,
            "dimension": len(embeddings_list[0]),
            "count": len(embeddings_list)
        }
    except HTTPException:
        # 重新抛出HTTP异常，不要被下面的except捕获
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")

@app.get("/health")
async def health_check():
    """健康检查接口"""
    return {"status": "healthy", "model_loaded": model is not None}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=5100)
