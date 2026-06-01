"""嵌入向量服务：调用外部 Embedding 服务将文本转换为向量"""
from __future__ import annotations

from typing import Any

import httpx

from memory.config import get_config


class EmbeddingService:
    """嵌入向量服务客户端"""

    def __init__(self) -> None:
        cfg = get_config()
        self._url = cfg.embedding_service_url
        self._dim = cfg.embedding_vector_dim
        self._batch_size = cfg.embedding_batch_size
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(60.0, connect=5.0),
                limits=httpx.Limits(max_connections=10),
            )
        return self._client

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """
        将文本列表转换为向量列表。

        参数:
            texts: 文本列表

        返回:
            向量列表，每个向量为 float 列表
        """
        if not texts:
            return []

        # 分批处理
        all_vectors: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            vectors = await self._embed_batch(batch)
            all_vectors.extend(vectors)

        return all_vectors

    async def embed_single(self, text: str) -> list[float]:
        """将单条文本转换为向量"""
        results = await self.embed([text])
        return results[0] if results else []

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """调用外部 Embedding 服务"""
        client = await self._get_client()

        try:
            resp = await client.post(
                self._url,
                json={"texts": texts},
            )
            resp.raise_for_status()
            data = resp.json()

            # 兼容不同返回格式: {"embeddings": [...]} 或 {"vectors": [...]} 或直接 [...]
            if isinstance(data, list):
                vectors = data
            elif "embeddings" in data:
                vectors = data["embeddings"]
            elif "vectors" in data:
                vectors = data["vectors"]
            elif "data" in data and isinstance(data["data"], list):
                # OpenAI 格式: {"data": [{"embedding": [...]}, ...]}
                vectors = [item["embedding"] for item in data["data"]]
            else:
                raise ValueError(f"无法解析 Embedding 服务返回格式: {list(data.keys())}")

            return vectors

        except Exception as e:
            print(f"[EMBEDDING] 调用失败: {e}")
            # 降级：返回零向量（fail-open 策略）
            # 注意：零向量在 Milvus COSINE 检索中会返回低相关度的结果，
            # 此时记忆检索退化为仅靠标签和图谱匹配。生产环境应确保 Embedding 服务可用。
            return [[0.0] * self._dim for _ in texts]


# 全局单例
_embedding_service: EmbeddingService | None = None


def get_embedding_service() -> EmbeddingService:
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """便捷函数：嵌入文本列表"""
    return await get_embedding_service().embed(texts)


async def embed_text(text: str) -> list[float]:
    """便捷函数：嵌入单条文本"""
    return await get_embedding_service().embed_single(text)
