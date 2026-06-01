"""元关联图谱：构建记忆间的多维度关联关系

不同于简单的关键词重叠关联，元关联图谱通过以下维度建立深层连接：

1. 实体关联（Entity Relation）：共享同一实体（人名、地名、项目名、技术名等）
2. 因果关联（Causal Relation）：A 是 B 的前置条件/原因/结果
3. 时序关联（Temporal Relation）：A 和 B 发生在同一时间段
4. 主题关联（Topic Relation）：属于同一主题域
5. 行为关联（Action Relation）：涉及相似的操作/行为模式

图谱采用邻接表存储，支持：
- 广度优先扩散检索（BFS spreading）：从种子记忆出发沿边扩散
- PageRank 权重传递：重要记忆的关联记忆也获得提升
- 衰减传播：距离越远权重越低
"""
from __future__ import annotations

import json
import re
import math
from collections import defaultdict, deque
from dataclasses import dataclass

from memory.schema import MemoryEntry


# ============================================================
# 实体识别
# ============================================================

# 常见的实体类型模式
_ENTITY_PATTERNS: dict[str, re.Pattern] = {
    "person_cn": re.compile(r"(?:李|王|张|刘|陈|杨|赵|黄|周|吴|徐|孙|胡|朱|高|林|何|郭|马|罗)[\u4e00-\u9fff]{1,2}"),
    "org_cn": re.compile(r"([\u4e00-\u9fff]{2,6}(?:公司|集团|团队|部门|中心|研究院|实验室|大学|学院))"),
    "tech": re.compile(r"(?:Python|Java|Go|Rust|React|Vue|Docker|Kubernetes|MySQL|Redis|MongoDB|"
                       r"PostgreSQL|Linux|Nginx|Git|API|SDK|HTTP|HTTPS|REST|gRPC|GraphQL|"
                       r"WebSocket|JSON|XML|CSS|HTML|TypeScript|Node\.js|Next\.js|"
                       r"机器学习|深度学习|神经网络|NLP|CV|NLP|大模型|LLM|RAG|Agent|"
                       r"Transformer|GPT|BERT|Embedding|向量|微调|训练|推理)"),
    "project": re.compile(r"([\u4e00-\u9fffA-Za-z0-9_-]{2,20}(?:项目|系统|平台|框架|工具|服务|应用|APP|模块|组件))"),
    "number": re.compile(r"\d+(?:\.\d+)?(?:%|万|亿|元|个|次|天|月|年|小时|分钟|秒|MB|GB|TB)?"),
    "url": re.compile(r"https?://[^\s]+"),
    "email": re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
    "date": re.compile(r"\d{4}[-/年]\d{1,2}[-/月]\d{1,2}[日号]?"),
}


def extract_entities(text: str) -> dict[str, list[str]]:
    """
    从文本中提取各类实体。

    返回:
        {实体类型: [实体值列表]}
    """
    entities: dict[str, list[str]] = {}
    seen: set[str] = set()

    for entity_type, pattern in _ENTITY_PATTERNS.items():
        matches = pattern.findall(text)
        unique_matches: list[str] = []
        for m in matches:
            m_clean = m.strip()
            if m_clean and m_clean not in seen:
                seen.add(m_clean)
                unique_matches.append(m_clean)
        if unique_matches:
            entities[entity_type] = unique_matches

    return entities


# ============================================================
# 关联关系类型
# ============================================================

@dataclass
class GraphEdge:
    """图谱中的一条边"""
    source_id: str           # 源记忆 ID
    target_id: str           # 目标记忆 ID
    relation_type: str       # 关系类型: entity_share, causal, temporal, topic, action
    weight: float = 1.0      # 边权重 [0, 1]
    evidence: str = ""       # 关联证据描述

    def to_dict(self) -> dict:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "relation_type": self.relation_type,
            "weight": self.weight,
            "evidence": self.evidence,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GraphEdge":
        return cls(
            source_id=d["source_id"],
            target_id=d["target_id"],
            relation_type=d["relation_type"],
            weight=d.get("weight", 1.0),
            evidence=d.get("evidence", ""),
        )


# ============================================================
# 关系构建器
# ============================================================

class RelationBuilder:
    """分析两个 MemoryEntry 之间的关联关系并构建边"""

    # 时序关系：时间差阈值（秒）
    TEMPORAL_THRESHOLD = 3600 * 24 * 7  # 7 天内的记忆视为时序相关

    def build_edges(
        self, new_entry: MemoryEntry, existing_entries: list[MemoryEntry]
    ) -> list[GraphEdge]:
        """构建新记忆与已有记忆之间的关联边"""
        edges: list[GraphEdge] = []

        new_entities = extract_entities(new_entry.content)
        new_keywords = self._parse_keywords(new_entry.keywords)
        new_path = new_entry.memory_palace_path
        new_type = new_entry.memory_type

        for existing in existing_entries:
            if existing.memory_id == new_entry.memory_id:
                continue

            existing_entities = extract_entities(existing.content)
            existing_keywords = self._parse_keywords(existing.keywords)

            # 1. 实体关联：共享实体
            edge = self._entity_share_edge(
                new_entry.memory_id, existing.memory_id,
                new_entities, existing_entities,
            )
            if edge:
                edges.append(edge)

            # 2. 主题关联：关键词重叠 + 同类型
            edge = self._topic_edge(
                new_entry.memory_id, existing.memory_id,
                new_keywords, existing_keywords,
                new_type, existing.memory_type,
            )
            if edge:
                edges.append(edge)

            # 3. 时序关联：时间接近
            edge = self._temporal_edge(new_entry, existing)
            if edge:
                edges.append(edge)

            # 4. 宫殿路径关联：路径层级相近
            edge = self._palace_path_edge(new_entry, existing)
            if edge:
                edges.append(edge)

            # 5. 因果/行为关联：基于模式匹配
            edge = self._causal_action_edge(new_entry, existing)
            if edge:
                edges.append(edge)

        return edges

    def _entity_share_edge(
        self,
        new_id: str, exist_id: str,
        new_entities: dict, exist_entities: dict,
    ) -> GraphEdge | None:
        """实体共享关联"""
        shared: list[str] = []
        for etype in set(list(new_entities.keys()) + list(exist_entities.keys())):
            new_set = set(new_entities.get(etype, []))
            exist_set = set(exist_entities.get(etype, []))
            overlap = new_set & exist_set
            shared.extend(overlap)

        if not shared:
            return None

        # 权重 = 共享实体数 / 总实体数（Jaccard 变体）
        all_entities = set()
        for ents in new_entities.values():
            all_entities.update(ents)
        for ents in exist_entities.values():
            all_entities.update(ents)
        weight = len(shared) / max(len(all_entities), 1)

        return GraphEdge(
            source_id=new_id,
            target_id=exist_id,
            relation_type="entity_share",
            weight=min(weight, 1.0),
            evidence=f"共享实体: {', '.join(shared[:5])}",
        )

    def _topic_edge(
        self,
        new_id: str, exist_id: str,
        new_kw: set, exist_kw: set,
        new_type: str, exist_type: str,
    ) -> GraphEdge | None:
        """主题关联"""
        overlap = new_kw & exist_kw
        if not overlap and new_type != exist_type:
            return None

        # 关键词 Jaccard
        union = len(new_kw | exist_kw)
        kw_sim = len(overlap) / max(union, 1) if overlap else 0

        # 类型相同加分
        type_bonus = 0.3 if new_type == exist_type else 0.0

        weight = kw_sim + type_bonus
        if weight < 0.3:
            return None

        evidence_parts = []
        if overlap:
            evidence_parts.append(f"共享关键词: {', '.join(list(overlap)[:3])}")
        if new_type == exist_type:
            evidence_parts.append(f"同为 {new_type} 类型")

        return GraphEdge(
            source_id=new_id,
            target_id=exist_id,
            relation_type="topic",
            weight=min(weight, 1.0),
            evidence="; ".join(evidence_parts),
        )

    def _temporal_edge(
        self, new_entry: MemoryEntry, exist_entry: MemoryEntry
    ) -> GraphEdge | None:
        """时序关联"""
        time_diff = abs(new_entry.created_at - exist_entry.created_at)
        if time_diff > self.TEMPORAL_THRESHOLD:
            return None

        # 时间越近权重越高（指数衰减）
        weight = math.exp(-time_diff / self.TEMPORAL_THRESHOLD)
        if weight < 0.2:
            return None

        hours = time_diff / 3600
        return GraphEdge(
            source_id=new_entry.memory_id,
            target_id=exist_entry.memory_id,
            relation_type="temporal",
            weight=weight,
            evidence=f"时间间隔约 {hours:.1f} 小时",
        )

    def _palace_path_edge(
        self, new_entry: MemoryEntry, exist_entry: MemoryEntry
    ) -> GraphEdge | None:
        """宫殿路径关联：共享路径前缀"""
        new_parts = new_entry.memory_palace_path.strip("/").split("/")
        exist_parts = exist_entry.memory_palace_path.strip("/").split("/")

        # 计算公共前缀长度
        common = 0
        for a, b in zip(new_parts, exist_parts):
            if a == b:
                common += 1
            else:
                break

        if common == 0:
            return None

        max_len = max(len(new_parts), len(exist_parts), 1)
        weight = common / max_len

        return GraphEdge(
            source_id=new_entry.memory_id,
            target_id=exist_entry.memory_id,
            relation_type="topic",
            weight=weight,
            evidence=f"路径前缀匹配: /{'/'.join(new_parts[:common])}",
        )

    # 因果/行为关联触发词
    _CAUSAL_TRIGGERS = [
        ("因为", "所以"), ("由于", "因此"), ("先", "然后"),
        ("第一步", "第二步"), ("问题", "解决"), ("需求", "实现"),
        ("before", "after"), ("cause", "effect"),
    ]
    _ACTION_TRIGGERS = [
        "创建", "删除", "修改", "更新", "部署", "测试", "发布",
        "安装", "配置", "启动", "停止", "重启", "备份", "恢复",
        "create", "delete", "update", "deploy", "test", "release",
    ]

    def _causal_action_edge(
        self, new_entry: MemoryEntry, exist_entry: MemoryEntry
    ) -> GraphEdge | None:
        """因果/行为关联"""
        new_text = new_entry.content.lower()
        exist_text = exist_entry.content.lower()

        # 检查因果触发词对
        for cause, effect in self._CAUSAL_TRIGGERS:
            if (cause in new_text and effect in exist_text) or \
               (cause in exist_text and effect in new_text):
                return GraphEdge(
                    source_id=new_entry.memory_id,
                    target_id=exist_entry.memory_id,
                    relation_type="causal",
                    weight=0.6,
                    evidence=f"因果关联: {cause} → {effect}",
                )

        # 检查行为词重叠
        new_actions = {t for t in self._ACTION_TRIGGERS if t in new_text}
        exist_actions = {t for t in self._ACTION_TRIGGERS if t in exist_text}
        shared_actions = new_actions & exist_actions
        if shared_actions:
            return GraphEdge(
                source_id=new_entry.memory_id,
                target_id=exist_entry.memory_id,
                relation_type="action",
                weight=0.5,
                evidence=f"行为关联: {', '.join(list(shared_actions)[:3])}",
            )

        return None

    @staticmethod
    def _parse_keywords(keywords_str: str) -> set[str]:
        """解析关键词字符串为集合"""
        if not keywords_str:
            return set()
        try:
            return set(json.loads(keywords_str))
        except (json.JSONDecodeError, TypeError):
            return set(k.strip() for k in keywords_str.split(",") if k.strip())


# ============================================================
# 记忆图谱（Memory Graph）
# ============================================================

class MemoryGraph:
    """
    记忆元关联图谱。

    数据结构：邻接表
    - _adjacency: {memory_id: [GraphEdge, ...]}
    - _reverse_adjacency: {memory_id: [GraphEdge, ...]}  反向边索引

    核心操作：
    - add_edges: 批量添加边
    - bfs_spread: 广度优先扩散检索
    - pagerank_boost: PageRank 风格权重传递
    """

    def __init__(self):
        # 正向邻接表: source -> [edges to targets]
        self._adjacency: dict[str, list[GraphEdge]] = defaultdict(list)
        # 反向邻接表: target -> [edges from sources]
        self._reverse_adjacency: dict[str, list[GraphEdge]] = defaultdict(list)

    def add_edges(self, edges: list[GraphEdge]) -> None:
        """批量添加边"""
        for edge in edges:
            self._adjacency[edge.source_id].append(edge)
            self._reverse_adjacency[edge.target_id].append(edge)

    def add_edge(self, edge: GraphEdge) -> None:
        """添加单条边"""
        self._adjacency[edge.source_id].append(edge)
        self._reverse_adjacency[edge.target_id].append(edge)

    def get_neighbors(self, memory_id: str, direction: str = "both") -> list[GraphEdge]:
        """
        获取邻居边。

        direction: "out"(出边), "in"(入边), "both"(双向)
        """
        edges: list[GraphEdge] = []
        if direction in ("out", "both"):
            edges.extend(self._adjacency.get(memory_id, []))
        if direction in ("in", "both"):
            edges.extend(self._reverse_adjacency.get(memory_id, []))
        return edges

    def bfs_spread(
        self,
        seed_ids: list[str],
        max_depth: int = 2,
        decay_factor: float = 0.5,
        min_weight: float = 0.1,
    ) -> dict[str, float]:
        """
        广度优先扩散检索。

        从种子记忆出发，沿图谱边扩散，越远权重越低。

        参数:
            seed_ids: 种子记忆 ID 列表
            max_depth: 最大扩散深度
            decay_factor: 每层衰减系数
            min_weight: 最低权重阈值，低于此值的节点丢弃

        返回:
            {memory_id: 扩散权重}
        """
        # BFS 队列: (node_id, depth, accumulated_weight)
        queue: deque[tuple[str, int, float]] = deque()
        visited: dict[str, float] = {}  # node_id -> best_weight

        for sid in seed_ids:
            queue.append((sid, 0, 1.0))
            visited[sid] = 1.0

        while queue:
            node_id, depth, weight = queue.popleft()

            if depth >= max_depth:
                continue

            for edge in self.get_neighbors(node_id):
                neighbor_id = (
                    edge.target_id if edge.source_id == node_id else edge.source_id
                )
                new_weight = weight * edge.weight * decay_factor

                if new_weight < min_weight:
                    continue

                # 如果已经访问过且权重更高则更新
                if neighbor_id not in visited or new_weight > visited[neighbor_id]:
                    visited[neighbor_id] = new_weight
                    queue.append((neighbor_id, depth + 1, new_weight))

        # 移除种子节点自身
        for sid in seed_ids:
            visited.pop(sid, None)

        return visited

    def pagerank_boost(
        self,
        base_scores: dict[str, float],
        iterations: int = 3,
        damping: float = 0.85,
    ) -> dict[str, float]:
        """
        PageRank 风格权重传递。

        高重要性记忆的邻居获得部分权重提升。

        参数:
            base_scores: {memory_id: 基础分数}
            iterations: 迭代次数
            damping: 阻尼系数

        返回:
            {memory_id: 调整后的分数}
        """
        all_ids = set(base_scores.keys())
        # 收集所有相关节点
        for mid in list(base_scores.keys()):
            for edge in self.get_neighbors(mid):
                all_ids.add(edge.source_id)
                all_ids.add(edge.target_id)

        # 初始化
        scores = {mid: base_scores.get(mid, 0.0) for mid in all_ids}
        n = len(all_ids)

        for _ in range(iterations):
            new_scores: dict[str, float] = {}
            for mid in all_ids:
                rank = (1 - damping) * base_scores.get(mid, 0.0)
                # 从邻居汇聚权重
                neighbor_sum = 0.0
                for edge in self.get_neighbors(mid):
                    neighbor_id = (
                        edge.target_id if edge.source_id == mid else edge.source_id
                    )
                    neighbor_sum += scores.get(neighbor_id, 0.0) * edge.weight

                rank += damping * neighbor_sum / max(n, 1)
                new_scores[mid] = rank
            scores = new_scores

        return scores

    def get_graph_stats(self) -> dict:
        """获取图谱统计信息"""
        all_nodes = set()
        for src, edges in self._adjacency.items():
            all_nodes.add(src)
            for e in edges:
                all_nodes.add(e.target_id)

        edge_count = sum(len(edges) for edges in self._adjacency.values())

        relation_types: dict[str, int] = defaultdict(int)
        for edges in self._adjacency.values():
            for e in edges:
                relation_types[e.relation_type] += 1

        return {
            "node_count": len(all_nodes),
            "edge_count": edge_count,
            "relation_types": dict(relation_types),
        }

    def clear(self) -> None:
        """清空图谱"""
        self._adjacency.clear()
        self._reverse_adjacency.clear()

    def to_serializable(self) -> dict:
        """导出为可序列化格式"""
        edges_data = []
        for edges in self._adjacency.values():
            for e in edges:
                edges_data.append(e.to_dict())
        return {"edges": edges_data}

    @classmethod
    def from_serializable(cls, data: dict) -> "MemoryGraph":
        """从可序列化格式恢复"""
        graph = cls()
        for edge_dict in data.get("edges", []):
            graph.add_edge(GraphEdge.from_dict(edge_dict))
        return graph


# ============================================================
# 全局单例
# ============================================================

_graph: MemoryGraph | None = None
_relation_builder: RelationBuilder | None = None


def get_memory_graph() -> MemoryGraph:
    global _graph
    if _graph is None:
        _graph = MemoryGraph()
    return _graph


def get_relation_builder() -> RelationBuilder:
    global _relation_builder
    if _relation_builder is None:
        _relation_builder = RelationBuilder()
    return _relation_builder
