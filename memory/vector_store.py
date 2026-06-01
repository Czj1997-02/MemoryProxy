"""向量数据库（Milvus）操作层

基于 pymilvus 官方 Python SDK (>=3.0) 的 MilvusClient API 实现。
支持：
- 数据库自动创建（MILVUS_DB_NAME 不存在时自动创建）
- Collection 自动创建 + 自动加载
- 按 MEMORY_USER 进行数据隔离
- 连接复用与生命周期管理
"""
from __future__ import annotations

import asyncio
from typing import Any

from pymilvus import (
    MilvusClient,
    DataType,
)

from memory.config import get_config
from memory.schema import MemoryEntry, MemoryQueryResult


# ============================================================
# Collection Schema 定义
# ============================================================

# 标量字段定义（id 为 VARCHAR 主键，不含 embedding 向量字段）
_SCALAR_FIELDS = [
    {"name": "memory_id", "dtype": DataType.VARCHAR, "max_length": 64},
    {"name": "user_id", "dtype": DataType.VARCHAR, "max_length": 512},
    {"name": "content", "dtype": DataType.VARCHAR, "max_length": 65535},
    {"name": "summary", "dtype": DataType.VARCHAR, "max_length": 2048},
    {"name": "keywords", "dtype": DataType.VARCHAR, "max_length": 2048},
    {"name": "memory_type", "dtype": DataType.VARCHAR, "max_length": 32},
    {"name": "importance", "dtype": DataType.FLOAT},
    {"name": "related_ids", "dtype": DataType.VARCHAR, "max_length": 4096},
    {"name": "memory_palace_path", "dtype": DataType.VARCHAR, "max_length": 1024},
    {"name": "tags", "dtype": DataType.VARCHAR, "max_length": 8192},
    {"name": "sentiment", "dtype": DataType.VARCHAR, "max_length": 16},
    {"name": "created_at", "dtype": DataType.FLOAT},
    {"name": "access_count", "dtype": DataType.INT64},
    {"name": "last_accessed_at", "dtype": DataType.FLOAT},
    {"name": "metadata", "dtype": DataType.VARCHAR, "max_length": 8192},
]

# 插入数据时字段顺序（不含 id 和 embedding，MilvusClient.insert 自动处理 id）
_INSERT_FIELD_NAMES = [f["name"] for f in _SCALAR_FIELDS] + ["embedding"]

# 搜索时输出的标量字段
_OUTPUT_FIELDS = [f["name"] for f in _SCALAR_FIELDS]

# 索引参数
INDEX_PARAMS = {
    "metric_type": "COSINE",
    "index_type": "IVF_FLAT",
    "params": {"nlist": 128},
}

# 搜索参数
SEARCH_PARAMS = {
    "metric_type": "COSINE",
    "params": {"nprobe": 16},
}


def _build_collection_schema(client: MilvusClient, vector_dim: int) -> Any:
    """
    使用 MilvusClient.create_schema() 构建完整的 CollectionSchema。

    包含：
    - id: INT64 主键（自增）
    - 所有标量字段（来自 _SCALAR_FIELDS）
    - embedding: FLOAT_VECTOR 向量字段
    """
    schema = client.create_schema(
        auto_id=True,
        enable_dynamic_field=False,
        description="Memory entries - 记忆模块数据表",
    )

    # 主键
    schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)

    # 标量字段
    for f in _SCALAR_FIELDS:
        schema.add_field(
            f["name"],
            f["dtype"],
            max_length=f.get("max_length"),
        )

    # 向量字段
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=vector_dim)

    return schema


def _prepare_index_params(field_name: str = "embedding") -> Any:
    """构建 MilvusClient 格式的索引参数"""
    idx = MilvusClient.prepare_index_params()
    idx.add_index(
        field_name=field_name,
        index_type=INDEX_PARAMS["index_type"],
        metric_type=INDEX_PARAMS["metric_type"],
        params=INDEX_PARAMS["params"],
    )
    return idx


# ============================================================
# VectorStore
# ============================================================

class VectorStore:
    """Milvus 向量数据库操作封装（基于 MilvusClient）"""

    def __init__(self) -> None:
        cfg = get_config()
        self._host = cfg.milvus_host
        self._port = cfg.milvus_port
        self._user = cfg.milvus_user
        self._password = cfg.milvus_password
        self._db_name = cfg.milvus_db_name
        self._collection_name = cfg.collection_name
        self._dim = cfg.embedding_vector_dim
        self._client: MilvusClient | None = None
        self._connected = False

    # ---------- 连接管理 ----------

    def connect(self) -> None:
        """
        建立 Milvus 连接。

        流程：
        1. 创建 MilvusClient 实例
        2. 检查并创建目标数据库（MILVUS_DB_NAME 不存在时自动创建）
        3. 切换到目标数据库
        4. 检查并创建 Collection + 索引
        5. 加载 Collection 到内存
        """
        if self._connected:
            return

        # 构建连接 URI
        uri = f"http://{self._host}:{self._port}"
        client_kwargs: dict[str, Any] = {"uri": uri}
        if self._user:
            client_kwargs["user"] = self._user
        if self._password:
            client_kwargs["password"] = self._password

        self._client = MilvusClient(**client_kwargs)

        # 检查并创建数据库
        self._ensure_database()

        # 切换到目标数据库
        if self._db_name and self._db_name != "default":
            self._client.use_database(self._db_name)

        print(f"[VECTOR_STORE] 已连接到 Milvus: {self._host}:{self._port}, "
              f"db={self._db_name}")

        # 检查并创建 Collection
        self._ensure_collection()

        self._connected = True

    def _ensure_database(self) -> None:
        """
        确保目标数据库存在，不存在则自动创建。

        使用 MilvusClient.list_databases() / create_database()。
        """
        if not self._db_name or self._db_name == "default":
            return
        if self._client is None:
            return

        try:
            db_list = self._client.list_databases()
            if self._db_name not in db_list:
                self._client.create_database(self._db_name)
                print(f"[VECTOR_STORE] 已创建数据库: {self._db_name}")
        except Exception as e:
            print(f"[VECTOR_STORE] 数据库操作异常: {e}")

    def _ensure_collection(self) -> None:
        """
        确保 Collection 存在，不存在则自动创建。

        创建时同步完成：
        - 定义 Schema（含标量字段 + 向量字段）
        - 创建 Collection
        - 创建向量索引
        - 加载 Collection 到内存
        """
        if self._client is None:
            return

        if self._client.has_collection(self._collection_name):
            print(f"[VECTOR_STORE] Collection 已存在: {self._collection_name}")
            # 确保已加载到内存
            try:
                load_state = self._client.get_load_state(self._collection_name)
                if isinstance(load_state, dict):
                    state = load_state.get("state", "")
                else:
                    state = str(load_state) if load_state else ""
                if state != "Loaded":
                    self._client.load_collection(self._collection_name)
                    print(f"[VECTOR_STORE] Collection 已加载: {self._collection_name}")
            except Exception:
                try:
                    self._client.load_collection(self._collection_name)
                except Exception:
                    pass  # 已加载时会抛异常，忽略
        else:
            # Collection 不存在，创建
            schema = _build_collection_schema(self._client, self._dim)
            index_params = _prepare_index_params()

            self._client.create_collection(
                collection_name=self._collection_name,
                schema=schema,
                index_params=index_params,
            )
            print(f"[VECTOR_STORE] 已创建 Collection: {self._collection_name}")
            print(f"[VECTOR_STORE] Collection 已加载到内存: {self._collection_name}")

    @property
    def client(self) -> MilvusClient:
        """获取 MilvusClient 实例（自动连接）"""
        if not self._client:
            self.connect()
        if not self._client:
            raise RuntimeError("MilvusClient 未初始化")
        return self._client

    # ---------- 数据操作 ----------

    def _entry_to_dict(self, entry: MemoryEntry, vec: list[float]) -> dict[str, Any]:
        """
        将 MemoryEntry + 向量转换为 MilvusClient.insert 所需的 dict。
        按 _INSERT_FIELD_NAMES 顺序构建。
        """
        return {
            "memory_id": entry.memory_id,
            "user_id": entry.user_id,
            "content": entry.content,
            "summary": entry.summary,
            "keywords": entry.keywords,
            "memory_type": entry.memory_type,
            "importance": entry.importance,
            "related_ids": entry.related_ids,
            "memory_palace_path": entry.memory_palace_path,
            "tags": entry.tags,
            "sentiment": entry.sentiment,
            "created_at": entry.created_at,
            "access_count": entry.access_count,
            "last_accessed_at": entry.last_accessed_at,
            "metadata": entry.metadata,
            "embedding": vec,
        }

    def insert(self, entries: list[MemoryEntry], vectors: list[list[float]]) -> list[str]:
        """
        批量插入记忆条目到 Milvus。

        参数:
            entries: 记忆条目列表
            vectors: 对应的向量列表（顺序一致）

        返回:
            成功插入的 memory_id 列表
        """
        if not entries:
            return []

        self.connect()

        data = [self._entry_to_dict(e, v) for e, v in zip(entries, vectors)]

        try:
            self.client.insert(
                collection_name=self._collection_name,
                data=data,
            )
            return [e.memory_id for e in entries]
        except Exception as e:
            print(f"[VECTOR_STORE] 插入失败: {e}")
            return []

    async def insert_async(
        self, entries: list[MemoryEntry], vectors: list[list[float]]
    ) -> list[str]:
        """异步插入（在线程池中执行同步 Milvus 操作）"""
        return await asyncio.to_thread(self.insert, entries, vectors)

    # ---------- 检索操作 ----------

    def search(
        self,
        query_vector: list[float],
        user_id: str = "SYSTEM",
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        filter_expr: str | None = None,
        extra_expr: str | None = None,
    ) -> list[MemoryQueryResult]:
        """
        向量相似度搜索，按 MEMORY_USER 进行数据隔离。

        隔离规则：
        - 默认过滤: user_id == "{user_id}" OR user_id == "SYSTEM"
        - 可通过 filter_expr 覆盖完整的过滤表达式
        - 可通过 extra_expr 追加额外的 AND 条件

        参数:
            query_vector: 查询向量
            user_id: 用户识别码（对应 MEMORY_USER）
            top_k: 返回数量上限
            similarity_threshold: 最低相似度阈值
            filter_expr: 完整过滤表达式（覆盖默认隔离规则）
            extra_expr: 额外过滤条件（与默认隔离规则 AND 组合）

        返回:
            匹配的记忆查询结果列表
        """
        cfg = get_config()
        top_k = top_k or cfg.top_k
        similarity_threshold = similarity_threshold or cfg.similarity_threshold

        self.connect()

        # 构建用户隔离过滤表达式
        if filter_expr:
            expr = filter_expr
        elif extra_expr:
            expr = (
                f'(user_id == "{user_id}" or user_id == "SYSTEM")'
                f' and ({extra_expr})'
            )
        else:
            expr = f'user_id == "{user_id}" or user_id == "SYSTEM"'

        try:
            results = self.client.search(
                collection_name=self._collection_name,
                data=[query_vector],
                anns_field="embedding",
                search_params=SEARCH_PARAMS,
                limit=top_k * 3,  # 多取一些，给混合检索留融合空间
                filter=expr,
                output_fields=_OUTPUT_FIELDS,
            )

            query_results: list[MemoryQueryResult] = []
            for hits in results:
                for hit in hits:
                    if hit.get("distance", 0) >= similarity_threshold:
                        entity = hit.get("entity", {})
                        entry = MemoryEntry.from_dict(entity)
                        query_results.append(
                            MemoryQueryResult(
                                entry=entry,
                                similarity_score=hit.get("distance", 0),
                                score_breakdown={"vector": hit.get("distance", 0)},
                            )
                        )

            return query_results

        except Exception as e:
            print(f"[VECTOR_STORE] 搜索失败: {e}")
            return []

    async def search_async(
        self,
        query_vector: list[float],
        user_id: str = "SYSTEM",
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        filter_expr: str | None = None,
        extra_expr: str | None = None,
    ) -> list[MemoryQueryResult]:
        """异步搜索"""
        return await asyncio.to_thread(
            self.search,
            query_vector, user_id, top_k,
            similarity_threshold, filter_expr, extra_expr,
        )

    def search_all(
        self,
        user_id: str = "SYSTEM",
        limit: int = 1000,
        filter_expr: str | None = None,
    ) -> list[MemoryEntry]:
        """
        获取指定用户的所有记忆条目。

        使用零向量搜索（similarity_threshold=0），
        用于标签索引重建和图谱构建。

        参数:
            user_id: 用户识别码
            limit: 最大返回数量
            filter_expr: 自定义过滤表达式
        """
        zero_vec = [0.0] * self._dim
        results = self.search(
            query_vector=zero_vec,
            user_id=user_id,
            top_k=limit,
            similarity_threshold=0.0,
            filter_expr=filter_expr,
        )
        return [r.entry for r in results]

    async def search_all_async(
        self, user_id: str = "SYSTEM", limit: int = 1000
    ) -> list[MemoryEntry]:
        """异步获取所有记忆"""
        return await asyncio.to_thread(self.search_all, user_id, limit)

    # ---------- 删除操作 ----------

    def delete_by_user(self, user_id: str) -> int:
        """
        删除指定用户的所有记忆（按 MEMORY_USER 隔离）。

        参数:
            user_id: 用户识别码

        返回:
            删除的记录数
        """
        self.connect()
        try:
            expr = f'user_id == "{user_id}"'
            result = self.client.delete(
                collection_name=self._collection_name,
                filter=expr,
            )
            # MilvusClient.delete 返回 dict: {"deleted_count": N} 或空 list
            if isinstance(result, dict):
                deleted = result.get("deleted_count", 0)
            elif isinstance(result, list):
                deleted = len(result)
            else:
                deleted = 0
            print(f"[VECTOR_STORE] 已删除用户 {user_id} 的 {deleted} 条记忆")
            return deleted
        except Exception as e:
            print(f"[VECTOR_STORE] 删除失败: {e}")
            return 0

    # ---------- 资源释放 ----------

    def close(self) -> None:
        """释放 Milvus 连接"""
        try:
            if self._client:
                self._client.close()
            self._connected = False
            self._client = None
        except Exception:
            pass


# ============================================================
# 全局单例
# ============================================================

_vector_store: VectorStore | None = None


def get_vector_store() -> VectorStore:
    """获取 VectorStore 全局单例"""
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store
