# knowledge/utils/embedding_utils.py
"""BGE-M3 Embedding 工具：通过 SiliconFlow OpenAI 兼容 API 获取稠密向量。"""

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

_embedding_client = None


def get_embedding_client() -> OpenAI:
    """获取单例 Embedding API 客户端（独立于 LLM 的 base_url / api_key）。"""
    global _embedding_client
    if _embedding_client is None:
        _embedding_client = OpenAI(
            base_url=os.getenv("EMBEDDING_API_BASE"),
            api_key=os.getenv("EMBEDDING_API_KEY"),
            timeout=20,
            max_retries=2,
        )
    return _embedding_client


def generate_embeddings(texts):
    """
    批量生成文本向量，保持与教程本地模型版本一致的返回结构。

    :param texts: 字符串或字符串列表
    :return: {"dense": [[1024维向量], ...], "sparse": [None, ...]}
             注意：SiliconFlow 的 /v1/embeddings 接口只返回稠密向量，
             不提供 BGE-M3 的稀疏向量，因此 sparse 对应项为 None。
    """
    if isinstance(texts, str):
        texts = [texts]
    if not texts:
        return {"dense": [], "sparse": []}

    response = get_embedding_client().embeddings.create(
        model=os.getenv("EMBEDDING_MODEL"),
        input=texts,
    )
    # 按 index 排序，确保返回顺序与输入顺序一致
    ordered = sorted(response.data, key=lambda item: item.index)
    dense = [item.embedding for item in ordered]
    return {"dense": dense, "sparse": [None] * len(dense)}
