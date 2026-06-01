"""记忆模块配置管理"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class MemoryConfig:
    """记忆模块全局配置"""

    # ---------- Milvus 向量数据库 ----------
    milvus_host: str = os.getenv("MILVUS_HOST", "127.0.0.1")
    milvus_port: int = int(os.getenv("MILVUS_PORT", "19530"))
    milvus_user: str = os.getenv("MILVUS_USER", "")
    milvus_password: str = os.getenv("MILVUS_PASSWORD", "")
    milvus_db_name: str = os.getenv("MILVUS_DB_NAME", "memory")

    # ---------- Embedding 服务 ----------
    embedding_service_url: str = os.getenv(
        "EMBEDDING_SERVICE_URL", "http://127.0.0.1:9958/embed"
    )
    embedding_vector_dim: int = int(os.getenv("EMBEDDING_VECTOR_DIMENSION", "512"))
    embedding_batch_size: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "1024"))

    # ---------- 内容分片 ----------
    chunk_size: int = int(os.getenv("EMBEDDING_CHUNK_SIZE", "512"))
    chunk_overlap: int = int(os.getenv("EMBEDDING_CHUNK_OVERLAP", "50"))

    # ---------- 记忆检索 ----------
    top_k: int = int(os.getenv("MEMORY_TOP_K", "5"))
    similarity_threshold: float = float(os.getenv("MEMORY_SIMILARITY_THRESHOLD", "0.6"))

    # ---------- 混合检索权重 ----------
    # 向量检索权重
    hybrid_vector_weight: float = float(os.getenv("HYBRID_VECTOR_WEIGHT", "1.0"))
    # 标签匹配权重
    hybrid_tag_weight: float = float(os.getenv("HYBRID_TAG_WEIGHT", "1.5"))
    # 图谱扩散权重
    hybrid_graph_weight: float = float(os.getenv("HYBRID_GRAPH_WEIGHT", "0.8"))

    # ---------- 图谱配置 ----------
    # 图谱扩散最大深度
    graph_spread_max_depth: int = int(os.getenv("GRAPH_SPREAD_MAX_DEPTH", "2"))
    # 图谱扩散衰减系数
    graph_spread_decay: float = float(os.getenv("GRAPH_SPREAD_DECAY", "0.5"))

    # ---------- 记忆存储策略 ----------
    async_store: bool = os.getenv("MEMORY_ASYNC_STORE", "true").lower() == "true"
    min_importance: float = float(os.getenv("MEMORY_MIN_IMPORTANCE", "0.3"))

    # ---------- 可选的 LLM 服务（用于增强摘要/标签质量） ----------
    # LLM API 地址（兼容 OpenAI 协议），留空则不启用 LLM 增强
    llm_api_url: str = os.getenv("MEMORY_LLM_API_URL", "")
    # LLM API Key
    llm_api_key: str = os.getenv("MEMORY_LLM_API_KEY", "")
    # LLM 模型名称
    llm_model: str = os.getenv("MEMORY_LLM_MODEL", "gpt-3.5-turbo")
    # 是否使用 LLM 增强摘要生成（开启后会额外调用 LLM，增加延迟）
    llm_enhance_summary: bool = os.getenv("MEMORY_LLM_ENHANCE_SUMMARY", "false").lower() == "true"
    # 是否使用 LLM 增强标签提取
    llm_enhance_tags: bool = os.getenv("MEMORY_LLM_ENHANCE_TAGS", "false").lower() == "true"

    # ---------- 时序数据库 ----------
    # 后端类型: "sqlite"（默认）或 "mysql"
    timeline_db_type: str = os.getenv("TIMELINE_DB_TYPE", "sqlite").lower()
    # MySQL 连接信息（仅 timeline_db_type=mysql 时生效）
    timeline_mysql_host: str = os.getenv("TIMELINE_MYSQL_HOST", "127.0.0.1")
    timeline_mysql_port: int = int(os.getenv("TIMELINE_MYSQL_PORT", "3306"))
    timeline_mysql_user: str = os.getenv("TIMELINE_MYSQL_USER", "root")
    timeline_mysql_password: str = os.getenv("TIMELINE_MYSQL_PASSWORD", "")
    timeline_mysql_database: str = os.getenv("TIMELINE_MYSQL_DATABASE", "memorys")

    # ---------- Collection 名称 ----------
    collection_name: str = "memory_entries"


# 全局单例
_config: MemoryConfig | None = None


def get_config() -> MemoryConfig:
    """获取记忆配置单例"""
    global _config
    if _config is None:
        _config = MemoryConfig()
    return _config
