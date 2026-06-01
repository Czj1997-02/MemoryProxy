"""记忆模块核心包

提供可插拔的记忆能力：
- 记忆读取（Recall）：混合检索 = 向量语义 + 标签精确匹配 + 元关联图谱扩散
- 记忆存储（Store）：分析对话内容，提取多级标签，构建图谱关联
- 时序存储（Timeline）：SQLite 记录完整对话时间线，支持分页查询
- 多级抽象标签体系：领域/主题/实体/特征 四层标签 + 行为/状态/时间/情感标签
- 元关联图谱：实体共享、因果、时序、主题、行为 五维关系
- 联想记忆法、宫殿记忆法、聚类分析等多种记忆方法
"""
from memory.manager import get_memory_manager, MemoryManager
from memory.schema import MemoryEntry, MemoryQueryResult
from memory.config import get_config, MemoryConfig

__all__ = [
    "get_memory_manager",
    "MemoryManager",
    "MemoryEntry",
    "MemoryQueryResult",
    "get_config",
    "MemoryConfig",
]
