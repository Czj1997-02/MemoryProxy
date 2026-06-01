"""记忆管理器：协调记忆的读取、存储、检索全流程

检索策略：向量 + 标签精确匹配 + 元关联图谱扩散 → 三路融合
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

from memory.config import get_config
from memory.schema import MemoryEntry, MemoryQueryResult
from memory.chunker import chunk_text
from memory.embedding import get_embedding_service, embed_texts, embed_text
from memory.vector_store import get_vector_store
from memory.analyzer import analyze_content, extract_query_tags


class MemoryManager:
    """
    记忆管理器。

    职责：
    1. 记忆读取（Recall）：混合检索 - 向量 + 标签 + 图谱扩散
    2. 记忆存储（Store）：分析内容、构建标签、建立图谱关联
    3. 记忆整合：格式化记忆上下文注入对话
    """

    def __init__(self) -> None:
        self._store = get_vector_store()
        self._embed = get_embedding_service()
        self._cfg = get_config()
        self._store_tasks: list[asyncio.Task] = []
        self._index_initialized = False

    async def _ensure_indices(self, user_id: str) -> None:
        """确保标签索引和图谱已从 Milvus 加载（懒加载，仅首次调用时执行）"""
        if self._index_initialized:
            return

        from memory.tag_system import get_tag_index
        from memory.relation_graph import get_memory_graph, get_relation_builder

        tag_index = get_tag_index()
        memory_graph = get_memory_graph()
        relation_builder = get_relation_builder()

        try:
            # 从 Milvus 加载已有记忆
            all_entries = await self._store.search_all_async(user_id, limit=2000)
            print(f"[MEMORY] 从 Milvus 加载了 {len(all_entries)} 条已有记忆用于索引重建")

            # 1) 重建标签索引（O(n)）
            for entry in all_entries:
                try:
                    tags = json.loads(entry.tags) if entry.tags else {}
                except (json.JSONDecodeError, TypeError):
                    tags = {}
                if tags:
                    tag_index.index(entry.memory_id, tags)

            # 2) 重建图谱：仅在记忆量不大时做全量建图（O(n²)，受阈值限制）
            max_graph_entries = 300
            if len(all_entries) <= max_graph_entries:
                for i, entry in enumerate(all_entries):
                    # 只与后续记忆建边，避免重复
                    others = all_entries[i + 1:]
                    if others:
                        edges = relation_builder.build_edges(entry, others)
                        memory_graph.add_edges(edges)
            else:
                print(f"[MEMORY] 记忆量({len(all_entries)})超过图谱阈值({max_graph_entries})，"
                      f"跳过全量建图，后续采用增量构建")

            self._index_initialized = True
            stats = memory_graph.get_graph_stats()
            tag_stats = tag_index.get_stats()
            print(f"[MEMORY] 索引初始化完成: 图谱({stats}), 标签({tag_stats})")

        except Exception as e:
            print(f"[MEMORY] 索引初始化失败（将以纯向量模式运行）: {e}")
            self._index_initialized = True  # 标记已尝试，避免反复失败

    async def recall(
        self,
        messages: list[dict[str, Any]],
        user_id: str = "SYSTEM",
        top_k: int | None = None,
    ) -> list[MemoryQueryResult]:
        """
        混合检索记忆：向量 + 标签 + 图谱扩散。

        参数:
            messages: OpenAI 格式的 messages 列表
            user_id: 用户识别码
            top_k: 返回数量
        """
        await self._ensure_indices(user_id)

        # 提取查询文本
        query_parts: list[str] = []
        for msg in messages:
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, str):
                    query_parts.append(content)

        if not query_parts:
            return []

        query_text = query_parts[-1]
        if len(query_parts) > 1:
            query_text = " ".join(query_parts[-3:])

        if len(query_text) > 1000:
            from memory.analyzer import generate_summary
            query_text = generate_summary(query_text, max_length=500)

        # 1. 向量检索
        query_vector = await embed_text(query_text)
        vector_results = await self._store.search_async(
            query_vector=query_vector,
            user_id=user_id,
            top_k=top_k,
        )

        # 2. 提取查询标签
        query_tags = extract_query_tags(query_text)
        print(f"[MEMORY] 查询标签: {json.dumps(query_tags, ensure_ascii=False)}")

        # 3. 混合检索：向量 + 标签 + 图谱
        from memory.tag_system import get_hybrid_retriever
        hybrid = get_hybrid_retriever()
        results = hybrid.retrieve(
            query_text=query_text,
            query_tags=query_tags,
            vector_results=vector_results,
            user_id=user_id,
        )

        # 截取 top_k
        top_k = top_k or self._cfg.top_k
        results = results[:top_k]

        # 打印调试信息
        print(f"[MEMORY] 混合检索结果: {len(results)} 条 (user={user_id})")
        for r in results[:5]:
            breakdown = r.score_breakdown
            parts = []
            if breakdown.get("vector", 0) > 0:
                parts.append(f"vec={breakdown['vector']:.3f}")
            if breakdown.get("tag", 0) > 0:
                parts.append(f"tag={breakdown['tag']:.3f}")
            if breakdown.get("graph", 0) > 0:
                parts.append(f"graph={breakdown['graph']:.3f}")
            score_info = ", ".join(parts)
            print(f"  [{r.similarity_score:.3f}] ({score_info}) {r.entry.summary[:80]}")

        return results

    async def store(
        self,
        messages: list[dict[str, Any]],
        user_id: str = "SYSTEM",
        timeline_ids: list[int] | None = None,
    ) -> list[str]:
        """
        记忆存储：分析内容、生成标签、建立图谱关联。

        参数:
            messages: OpenAI 格式的 messages 列表
            user_id: 用户识别码
            timeline_ids: 对应的时序表记录 ID 列表（用于回填关联）

        返回:
            成功插入 Milvus 的 memory_id 列表
        """
        cfg = self._cfg
        await self._ensure_indices(user_id)

        # 提取消息内容
        contents: list[dict[str, str]] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if isinstance(content, str) and content.strip():
                contents.append({"role": role, "content": content})

        if not contents:
            return []

        # 按 user/assistant 分组
        memory_units: list[str] = []
        current_unit: list[str] = []
        last_role = None

        for item in contents:
            if item["role"] == "system":
                continue
            if last_role and item["role"] != last_role:
                if current_unit:
                    memory_units.append(" ".join(current_unit))
                current_unit = []
            current_unit.append(item["content"])
            last_role = item["role"]

        if current_unit:
            memory_units.append(" ".join(current_unit))

        memory_units = [u for u in memory_units if len(u) >= 10]
        if not memory_units:
            return []

        # 获取已有记忆
        existing = await self._get_recent_entries(user_id, limit=50)

        # 分析每条记忆单元
        entries: list[MemoryEntry] = []
        all_chunks: list[str] = []

        for unit in memory_units:
            entry = await analyze_content(unit, user_id, existing)
            if entry.importance < cfg.min_importance:
                print(f"[MEMORY] 跳过低重要性记忆: {entry.summary[:60]} (importance={entry.importance:.2f})")
                continue

            entries.append(entry)

            if len(unit) > cfg.chunk_size:
                chunks = chunk_text(unit)
                all_chunks.extend(chunks)
            else:
                all_chunks.append(unit)

        if not entries:
            return []

        # 生成向量
        vectors = await embed_texts(all_chunks)

        # 合并向量
        chunk_idx = 0
        final_vectors: list[list[float]] = []
        final_entries: list[MemoryEntry] = []

        for entry in entries:
            content_len = len(entry.content)
            num_chunks = max(1, (content_len + cfg.chunk_size - 1) // cfg.chunk_size)
            num_chunks = min(num_chunks, len(vectors) - chunk_idx)

            if num_chunks <= 0 or chunk_idx >= len(vectors):
                continue

            chunk_vectors = vectors[chunk_idx : chunk_idx + num_chunks]
            chunk_idx += num_chunks

            if chunk_vectors:
                avg_vector = [
                    sum(dims) / len(chunk_vectors)
                    for dims in zip(*chunk_vectors)
                ]
                final_vectors.append(avg_vector)
                final_entries.append(entry)

        inserted_ids: list[str] = []

        if final_entries:
            # 存入 Milvus
            inserted_ids = await self._store.insert_async(final_entries, final_vectors)
            print(f"[MEMORY] 存储了 {len(inserted_ids)} 条记忆 (user={user_id})")

            # 回填时序表的 memory_ids 关联
            if timeline_ids and inserted_ids:
                self._link_timeline_to_memories(user_id, timeline_ids, inserted_ids)

            # 更新标签索引和元关联图谱
            from memory.tag_system import get_tag_index
            from memory.relation_graph import get_memory_graph, get_relation_builder

            tag_index = get_tag_index()
            memory_graph = get_memory_graph()
            relation_builder = get_relation_builder()

            for entry in final_entries:
                # 更新标签索引
                try:
                    tags = json.loads(entry.tags) if entry.tags else {}
                except (json.JSONDecodeError, TypeError):
                    tags = {}
                if tags:
                    tag_index.index(entry.memory_id, tags)

                # 构建图谱关联
                if existing:
                    edges = relation_builder.build_edges(entry, existing)
                    memory_graph.add_edges(edges)

                print(f"  [{entry.memory_type}] tags={len(tags)} {entry.summary[:80]}")

        return inserted_ids

    @staticmethod
    def _link_timeline_to_memories(
        user_id: str, timeline_ids: list[int], memory_ids: list[str]
    ) -> None:
        """回填时序表记录中的 memory_ids 关联字段"""
        try:
            from memory.timeline_store import get_timeline_store
            timeline = get_timeline_store()
            timeline.update_memory_ids(timeline_ids, memory_ids)
            print(f"[MEMORY] 已关联 {len(timeline_ids)} 条时序记录 -> {len(memory_ids)} 条向量记忆")
        except Exception as e:
            print(f"[MEMORY] 时序关联回填失败: {e}")

    def store_background(
        self,
        messages: list[dict[str, Any]],
        user_id: str = "SYSTEM",
        timeline_ids: list[int] | None = None,
    ) -> None:
        """后台异步存储记忆，不阻塞响应。"""
        task = asyncio.create_task(self.store(messages, user_id, timeline_ids))
        self._store_tasks.append(task)
        self._store_tasks = [t for t in self._store_tasks if not t.done()]

    async def _get_recent_entries(
        self, user_id: str, limit: int = 50
    ) -> list[MemoryEntry]:
        """获取最近的记忆条目"""
        dim = self._cfg.embedding_vector_dim
        zero_vec = [0.0] * dim
        results = await self._store.search_async(
            query_vector=zero_vec,
            user_id=user_id,
            top_k=limit,
            similarity_threshold=0.0,
        )
        return [r.entry for r in results]

    def format_memory_context(
        self, results: list[MemoryQueryResult], max_chars: int = 2000
    ) -> str:
        """
        将检索到的记忆格式化为可注入对话的上下文字符串。

        参数:
            results: 记忆检索结果列表
            max_chars: 最大输出字符数（注意：非 token 数，为粗略估算）

        增强：展示标签信息帮助模型理解记忆分类。
        """
        if not results:
            return ""

        lines: list[str] = ["[相关记忆]"]
        char_count = 0

        for i, r in enumerate(results):
            entry = r.entry

            parts: list[str] = []
            if entry.summary:
                parts.append(entry.summary)
            else:
                content = entry.content
                if len(content) > 200:
                    content = content[:200] + "..."
                parts.append(content)

            # 添加标签信息
            try:
                tags = json.loads(entry.tags) if entry.tags else {}
            except (json.JSONDecodeError, TypeError):
                tags = {}

            tag_parts = []
            for cat in ["domain", "topic", "entity", "feature"]:
                if cat in tags and tags[cat]:
                    tag_parts.append(f"{cat}:{','.join(tags[cat][:2])}")
            if tag_parts:
                parts.append(f"[{' | '.join(tag_parts)}]")

            line = f"{i + 1}. {' '.join(parts)}"
            char_count += len(line)
            if char_count > max_chars:
                break
            lines.append(line)

        return "\n".join(lines)


# 全局单例
_manager: MemoryManager | None = None


def get_memory_manager() -> MemoryManager:
    global _manager
    if _manager is None:
        _manager = MemoryManager()
    return _manager
