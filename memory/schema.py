"""记忆数据结构定义"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
import json
import uuid


@dataclass
class MemoryEntry:
    """单条记忆条目"""

    # 记忆唯一ID
    memory_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    # 用户识别码（SYSTEM 或用户自定义）
    user_id: str = "SYSTEM"
    # 原始内容
    content: str = ""
    # 内容摘要（结构化提炼后的简短表示）
    summary: str = ""
    # 关键词列表，JSON 数组字符串
    keywords: str = "[]"
    # 记忆类型: episodic(情景), semantic(语义), procedural(过程), factual(事实)
    memory_type: str = "semantic"
    # 记忆重要性评分 [0, 1]
    importance: float = 0.5
    # 关联记忆ID列表（联想记忆），JSON 数组字符串
    related_ids: str = "[]"
    # 记忆宫殿路径（层级分类路径，如 "/工作/项目A/技术方案"）
    memory_palace_path: str = "/"
    # 多级标签（JSON），格式: {"domain": [...], "topic": [...], "entity": [...], ...}
    tags: str = "{}"
    # 情感标签: positive, negative, neutral
    sentiment: str = "neutral"
    # 创建时间戳（Unix 秒）
    created_at: float = field(default_factory=lambda: datetime.now().timestamp())
    # 访问次数（用于增强检索权重）
    access_count: int = 0
    # 最后访问时间戳
    last_accessed_at: float = 0.0
    # 元数据 JSON
    metadata: str = "{}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "user_id": self.user_id,
            "content": self.content,
            "summary": self.summary,
            "keywords": self.keywords,
            "memory_type": self.memory_type,
            "importance": self.importance,
            "related_ids": self.related_ids,
            "memory_palace_path": self.memory_palace_path,
            "tags": self.tags,
            "sentiment": self.sentiment,
            "created_at": self.created_at,
            "access_count": self.access_count,
            "last_accessed_at": self.last_accessed_at,
            "metadata": self.metadata,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "MemoryEntry":
        return cls(
            memory_id=d.get("memory_id", str(uuid.uuid4())),
            user_id=d.get("user_id", "SYSTEM"),
            content=d.get("content", ""),
            summary=d.get("summary", ""),
            keywords=d.get("keywords", "[]"),
            memory_type=d.get("memory_type", "semantic"),
            importance=float(d.get("importance", 0.5)),
            related_ids=d.get("related_ids", "[]"),
            memory_palace_path=d.get("memory_palace_path", "/"),
            tags=d.get("tags", "{}"),
            sentiment=d.get("sentiment", "neutral"),
            created_at=float(d.get("created_at", 0)),
            access_count=int(d.get("access_count", 0)),
            last_accessed_at=float(d.get("last_accessed_at", 0)),
            metadata=d.get("metadata", "{}"),
        )


@dataclass
class MemoryQueryResult:
    """记忆查询结果"""

    entry: MemoryEntry
    similarity_score: float = 0.0
    # 各维度分项分数（用于调试和融合排序）
    score_breakdown: dict[str, float] = field(default_factory=dict)
