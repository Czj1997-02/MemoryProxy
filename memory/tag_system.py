"""多级抽象标签体系（Hierarchical Tag System）

通过层级化、多维度的标签实现对记忆的精确索引，
弥补纯向量检索在精确匹配上的不足。

标签体系架构（4 层 × N 维度）：

L0 - 领域标签（Domain）：顶层分类，如 技术、生活、工作、学习
L1 - 主题标签（Topic）：中粒度主题，如 Python、部署、项目管理
L2 - 实体标签（Entity）：具体实体，如 Docker、MySQL、张三
L3 - 特征标签（Feature）：细粒度特征，如 报错、优化、配置、安装

同时支持：
- 行为标签（Action）：创建、修复、询问、决策
- 时间标签（Temporal）：今天、本周、本月、Q1
- 状态标签（Status）：已完成、进行中、已废弃、待确认
- 情感标签（Sentiment）：正面、负面、中性、紧急

检索策略：
- 精确匹配（Exact Match）：标签完全一致 → 最高优先级
- 层级匹配（Hierarchical Match）：父标签匹配 → 子标签全部召回
- 关联匹配（Related Match）：标签在同一语义组 → 加权召回
- 向量匹配（Vector Match）：传统语义相似度 → 兜底
"""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime


# ============================================================
# 标签定义（可扩展的知识库）
# ============================================================

# L0 领域标签及其子域
DOMAIN_HIERARCHY: dict[str, dict] = {
    "技术": {
        "keywords": ["编程", "代码", "开发", "架构", "算法", "系统", "服务器", "API"],
        "sub_domains": ["后端", "前端", "AI", "运维", "数据库", "安全", "移动端", "嵌入式"],
    },
    "工作": {
        "keywords": ["项目", "会议", "需求", "任务", "汇报", "绩效", "团队", "协作"],
        "sub_domains": ["项目管理", "人事", "财务", "行政", "市场", "销售"],
    },
    "学习": {
        "keywords": ["课程", "教程", "考试", "笔记", "论文", "研究", "阅读", "练习"],
        "sub_domains": ["编程学习", "语言学习", "考试准备", "学术研究", "技能提升"],
    },
    "生活": {
        "keywords": ["健康", "饮食", "旅行", "购物", "娱乐", "家庭", "朋友", "爱好"],
        "sub_domains": ["健康", "饮食", "旅行", "购物", "娱乐", "社交", "家居"],
    },
    "创作": {
        "keywords": ["写作", "设计", "绘画", "音乐", "视频", "摄影", "内容", "作品"],
        "sub_domains": ["写作", "设计", "音视频", "摄影", "绘画"],
    },
}

# 行为标签
ACTION_TAGS: dict[str, list[str]] = {
    "创建": ["创建", "新建", "搭建", "初始化", "生成", "构建", "create", "init", "build", "setup"],
    "修复": ["修复", "解决", "修复", "debug", "排查", "修复bug", "fix", "resolve", "debug", "troubleshoot"],
    "查询": ["查询", "搜索", "查找", "检索", "了解", "search", "find", "query", "lookup"],
    "修改": ["修改", "更新", "调整", "优化", "重构", "改进", "update", "modify", "optimize", "refactor"],
    "决策": ["决定", "选择", "评估", "对比", "判断", "决策", "decide", "choose", "evaluate", "compare"],
    "部署": ["部署", "上线", "发布", "发布版本", "deploy", "release", "publish", "launch"],
    "配置": ["配置", "设置", "安装", "环境", "config", "configure", "install", "setup", "setting"],
    "沟通": ["讨论", "汇报", "通知", "同步", "沟通", "会议", "discuss", "meeting", "notify", "sync"],
    "学习": ["学习", "理解", "掌握", "熟悉", "研究", "learn", "understand", "study", "research"],
    "记录": ["记录", "备忘", "笔记", "总结", "note", "memo", "summary", "record"],
}

# 状态标签
STATUS_TAGS: dict[str, list[str]] = {
    "已完成": ["完成", "结束", "搞定", "done", "complete", "finished", "resolved"],
    "进行中": ["进行中", "正在", "处理中", "开发中", "in progress", "ongoing", "working on"],
    "待处理": ["待处理", "待办", "todo", "pending", "backlog", "计划"],
    "已废弃": ["废弃", "不用了", "过时", "deprecated", "obsolete", "outdated", "不再使用"],
    "需确认": ["需确认", "待确认", "不确定", "待定", "tbd", "to be confirmed"],
    "有问题": ["报错", "错误", "异常", "bug", "故障", "问题", "error", "exception", "failure", "issue"],
}

# 时间标签
def _get_temporal_tags() -> dict[str, list[str]]:
    """动态生成时间标签"""
    now = datetime.now()
    return {
        "今天": ["今天", "今日", "today"],
        "昨天": ["昨天", "昨日", "yesterday"],
        "本周": ["本周", "这周", "this week"],
        "本月": ["本月", "这个月", "this month"],
        "近期": ["最近", "近期", "近来", "recently", "lately"],
        "较早": ["之前", "以前", "过去", "上个月", "去年", "before", "previously"],
    }


# ============================================================
# 标签提取器
# ============================================================

class TagExtractor:
    """从记忆内容中提取多级标签"""

    def extract(self, text: str, keywords: list[str], memory_type: str) -> dict[str, list[str]]:
        """
        提取完整标签集。

        返回:
            {
                "domain": ["技术", "后端"],
                "topic": ["Python", "API开发"],
                "entity": ["Docker", "MySQL"],
                "feature": ["报错", "性能优化"],
                "action": ["修复", "查询"],
                "status": ["有问题"],
                "temporal": ["今天"],
                "sentiment": ["负面"],
            }
        """
        tags: dict[str, list[str]] = {
            "domain": self._extract_domain_tags(text),
            "topic": self._extract_topic_tags(text, keywords, memory_type),
            "entity": self._extract_entity_tags(text),
            "feature": self._extract_feature_tags(text, keywords),
            "action": self._extract_action_tags(text),
            "status": self._extract_status_tags(text),
            "temporal": self._extract_temporal_tags(text),
            "sentiment": self._extract_sentiment_tags(text),
        }
        return {k: v for k, v in tags.items() if v}  # 过滤空列表

    def _extract_domain_tags(self, text: str) -> list[str]:
        """提取领域标签（L0）"""
        matched: list[str] = []
        text_lower = text.lower()

        for domain, info in DOMAIN_HIERARCHY.items():
            score = 0
            for kw in info["keywords"]:
                if kw.lower() in text_lower:
                    score += 1
            if score >= 2:  # 至少匹配 2 个关键词
                matched.append(domain)
                # 检查子域
                for sub in info["sub_domains"]:
                    if sub.lower() in text_lower:
                        matched.append(sub)

        return matched

    def _extract_topic_tags(
        self, text: str, keywords: list[str], memory_type: str
    ) -> list[str]:
        """提取主题标签（L1）"""
        topics: list[str] = []

        # 从关键词中提取有意义的主题
        # 技术类主题
        tech_topics = {
            "Python": ["python", "pip", "django", "flask", "fastapi"],
            "JavaScript": ["javascript", "js", "node", "npm", "react", "vue", "angular"],
            "Docker": ["docker", "容器", "镜像", "container", "image"],
            "数据库": ["数据库", "sql", "mysql", "postgresql", "mongodb", "redis"],
            "Linux": ["linux", "ubuntu", "centos", "shell", "bash", "命令行"],
            "API": ["api", "接口", "rest", "graphql", "endpoint"],
            "AI/ML": ["ai", "机器学习", "深度学习", "模型", "训练", "推理", "llm", "gpt"],
            "部署": ["部署", "运维", "deploy", "devops", "ci/cd", "k8s", "kubernetes"],
            "前端": ["前端", "ui", "css", "html", "组件", "页面", "frontend"],
            "安全": ["安全", "加密", "认证", "权限", "security", "auth", "token"],
            "测试": ["测试", "单元测试", "集成测试", "test", "pytest", "jest"],
        }

        text_lower = text.lower()
        for topic, triggers in tech_topics.items():
            if any(t in text_lower for t in triggers):
                topics.append(topic)

        # 从关键词中筛选高信息量的作为主题
        for kw in keywords[:3]:
            if kw not in topics and len(kw) >= 2:
                topics.append(kw)

        # 记忆类型作为主题补充
        type_labels = {
            "procedural": "操作方法",
            "episodic": "事件经历",
            "semantic": "概念知识",
            "factual": "事实数据",
        }
        if memory_type in type_labels:
            topics.append(type_labels[memory_type])

        return topics[:5]

    def _extract_entity_tags(self, text: str) -> list[str]:
        """提取实体标签（L2）"""
        from memory.relation_graph import extract_entities
        entities = extract_entities(text)
        all_entities: list[str] = []
        for etype, values in entities.items():
            all_entities.extend(values)
        return all_entities[:8]

    # 特征标签关键词库
    _FEATURE_PATTERNS: dict[str, list[str]] = {
        "报错/异常": ["报错", "错误", "异常", "error", "exception", "traceback", "崩溃", "crash"],
        "性能问题": ["慢", "卡", "性能", "延迟", "超时", "timeout", "slow", "performance", "latency"],
        "配置相关": ["配置", "设置", "config", "参数", "环境变量", "env"],
        "兼容性": ["兼容", "版本", "不兼容", "compatibility", "version"],
        "安全问题": ["漏洞", "攻击", "注入", "泄露", "vulnerability", "injection", "leak"],
        "最佳实践": ["最佳实践", "推荐", "建议", "规范", "best practice", "recommendation"],
        "效率提升": ["效率", "自动化", "优化", "提效", "efficiency", "automation"],
        "数据问题": ["数据丢失", "不一致", "重复", "脏数据", "data loss", "inconsistency"],
        "用户体验": ["用户体验", "ux", "界面", "交互", "易用", "usability"],
        "网络问题": ["网络", "连接", "断连", "network", "connection", "dns"],
    }

    def _extract_feature_tags(self, text: str, keywords: list[str]) -> list[str]:
        """提取特征标签（L3）"""
        features: list[str] = []
        text_lower = text.lower()

        for feature, triggers in self._FEATURE_PATTERNS.items():
            if any(t.lower() in text_lower for t in triggers):
                features.append(feature)

        return features

    def _extract_action_tags(self, text: str) -> list[str]:
        """提取行为标签"""
        actions: list[str] = []
        text_lower = text.lower()

        for action, triggers in ACTION_TAGS.items():
            if any(t.lower() in text_lower for t in triggers):
                actions.append(action)

        return actions

    def _extract_status_tags(self, text: str) -> list[str]:
        """提取状态标签"""
        statuses: list[str] = []
        text_lower = text.lower()

        for status, triggers in STATUS_TAGS.items():
            if any(t.lower() in text_lower for t in triggers):
                statuses.append(status)

        return statuses

    def _extract_temporal_tags(self, text: str) -> list[str]:
        """提取时间标签"""
        temporal: list[str] = []
        text_lower = text.lower()
        temporal_tags = _get_temporal_tags()

        for tag, triggers in temporal_tags.items():
            if any(t.lower() in text_lower for t in triggers):
                temporal.append(tag)

        return temporal

    def _extract_sentiment_tags(self, text: str) -> list[str]:
        """提取情感标签"""
        from memory.analyzer import analyze_sentiment
        sentiment, _ = analyze_sentiment(text)

        tags = []
        if sentiment == "positive":
            tags.append("正面")
        elif sentiment == "negative":
            tags.append("负面")
        else:
            tags.append("中性")

        # 紧急度检测
        urgency_words = ["紧急", "尽快", "马上", "立即", "urgent", "asap", "急", "快点"]
        if any(w in text.lower() for w in urgency_words):
            tags.append("紧急")

        return tags


# ============================================================
# 标签索引（用于高效检索）
# ============================================================

class TagIndex:
    """
    标签倒排索引。

    结构：
    - _inverted: {tag_category: {tag_value: set[memory_id]}}
    - _hierarchy_cache: 层级关系缓存

    支持：
    - 精确标签匹配
    - 层级标签扩展（父标签 → 所有子标签）
    - 标签权重评分
    """

    def __init__(self):
        # 倒排索引: category -> tag_value -> set of memory_ids
        self._inverted: dict[str, dict[str, set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )
        # memory_id -> tags 的正向索引
        self._forward: dict[str, dict[str, list[str]]] = {}

    def index(self, memory_id: str, tags: dict[str, list[str]]) -> None:
        """索引一条记忆的标签"""
        # 正向索引
        self._forward[memory_id] = tags

        # 倒排索引
        for category, tag_values in tags.items():
            for tag in tag_values:
                self._inverted[category][tag].add(memory_id)

    def remove(self, memory_id: str) -> None:
        """移除一条记忆的标签索引"""
        if memory_id not in self._forward:
            return

        tags = self._forward.pop(memory_id)
        for category, tag_values in tags.items():
            for tag in tag_values:
                if tag in self._inverted[category]:
                    self._inverted[category][tag].discard(memory_id)

    def search_by_tags(
        self,
        query_tags: dict[str, list[str]],
        match_mode: str = "any",
        weights: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """
        根据标签精确检索。

        参数:
            query_tags: 查询标签，格式同 extract 返回值
            match_mode: "any"(任一匹配) / "all"(全部匹配) / "weighted"(加权)
            weights: 各类别标签的权重，如 {"domain": 1.5, "topic": 1.2, "entity": 2.0}

        返回:
            {memory_id: 标签匹配分数}
        """
        if weights is None:
            weights = {
                "domain": 1.0,
                "topic": 1.2,
                "entity": 2.0,    # 实体匹配权重最高
                "feature": 1.5,
                "action": 1.3,
                "status": 0.8,
                "temporal": 0.5,
                "sentiment": 0.3,
            }

        scores: dict[str, float] = defaultdict(float)
        matched_ids_per_category: list[set[str]] = []

        for category, tag_values in query_tags.items():
            category_weight = weights.get(category, 1.0)
            category_matched: set[str] = set()

            for tag in tag_values:
                if tag in self._inverted[category]:
                    mids = self._inverted[category][tag]
                    category_matched.update(mids)
                    for mid in mids:
                        scores[mid] += category_weight

            if category_matched:
                matched_ids_per_category.append(category_matched)

        if match_mode == "all" and matched_ids_per_category:
            # 必须在所有有查询标签的类别中都有匹配
            valid_ids = matched_ids_per_category[0]
            for cat_set in matched_ids_per_category[1:]:
                valid_ids = valid_ids & cat_set
            # 过滤掉不满足全部匹配的
            scores = {mid: scores[mid] for mid in valid_ids if mid in scores}

        return dict(scores)

    def get_tags(self, memory_id: str) -> dict[str, list[str]]:
        """获取指定记忆的标签"""
        return self._forward.get(memory_id, {})

    def get_stats(self) -> dict:
        """获取索引统计"""
        total_tags = sum(
            len(tag_map)
            for cat_map in self._inverted.values()
            for tag_map in [cat_map]
        )
        return {
            "indexed_memories": len(self._forward),
            "tag_categories": len(self._inverted),
            "total_unique_tags": total_tags,
        }

    def clear(self) -> None:
        """清空所有索引数据"""
        self._inverted.clear()
        self._forward.clear()


# ============================================================
# 混合检索引擎
# ============================================================

class HybridRetriever:
    """
    混合检索引擎：融合向量检索 + 标签精确匹配 + 图谱扩散。

    检索流程：
    1. 从查询文本提取标签
    2. 标签索引精确匹配 → 候选集 A
    3. 向量语义检索 → 候选集 B
    4. 图谱扩散（从 A ∩ B 的种子节点扩散）→ 候选集 C
    5. 三路结果融合排序（加权求和 + 去重）
    """

    def __init__(self, tag_index: TagIndex, memory_graph: "MemoryGraph"):
        self._tag_index = tag_index
        self._graph = memory_graph

    def retrieve(
        self,
        query_text: str,
        query_tags: dict[str, list[str]],
        vector_results: list["MemoryQueryResult"],
        user_id: str = "SYSTEM",
        fusion_weights: dict[str, float] | None = None,
    ) -> list["MemoryQueryResult"]:
        """
        混合检索主入口。

        参数:
            query_text: 查询文本
            query_tags: 从查询文本提取的标签
            vector_results: 向量检索结果
            user_id: 用户ID
            fusion_weights: 融合权重 {"vector": 1.0, "tag": 1.5, "graph": 0.8}

        返回:
            融合排序后的 MemoryQueryResult 列表（含分项分数）
        """
        from memory.schema import MemoryEntry, MemoryQueryResult
        from memory.config import get_config
        cfg = get_config()

        if fusion_weights is None:
            fusion_weights = {
                "vector": cfg.hybrid_vector_weight,
                "tag": cfg.hybrid_tag_weight,
                "graph": cfg.hybrid_graph_weight,
            }

        # 收集所有候选 memory_id 及其分项分数
        candidate_scores: dict[str, dict[str, float]] = defaultdict(
            lambda: {"vector": 0.0, "tag": 0.0, "graph": 0.0}
        )
        # memory_id -> MemoryQueryResult 映射
        result_map: dict[str, "MemoryQueryResult"] = {}

        # --- 1. 向量检索结果 ---
        for r in vector_results:
            mid = r.entry.memory_id
            candidate_scores[mid]["vector"] = r.similarity_score
            result_map[mid] = r

        # --- 2. 标签精确匹配 ---
        if query_tags:
            tag_scores = self._tag_index.search_by_tags(
                query_tags, match_mode="weighted"
            )
            max_tag_score = max(tag_scores.values()) if tag_scores else 1.0
            for mid, score in tag_scores.items():
                candidate_scores[mid]["tag"] = score / max_tag_score  # 归一化

        # --- 3. 图谱扩散 ---
        # 种子节点：同时被向量和标签命中的（或向量 top 3）
        seed_ids: list[str] = []
        for mid in candidate_scores:
            if candidate_scores[mid]["vector"] > 0 and candidate_scores[mid]["tag"] > 0:
                seed_ids.append(mid)
        if not seed_ids:
            sorted_by_vec = sorted(
                candidate_scores.items(),
                key=lambda x: x[1]["vector"],
                reverse=True,
            )
            seed_ids = [mid for mid, _ in sorted_by_vec[:3]]

        if seed_ids:
            graph_scores = self._graph.bfs_spread(
                seed_ids,
                max_depth=cfg.graph_spread_max_depth,
                decay_factor=cfg.graph_spread_decay,
                min_weight=0.1,
            )
            max_graph_score = max(graph_scores.values()) if graph_scores else 1.0
            for mid, score in graph_scores.items():
                candidate_scores[mid]["graph"] = score / max_graph_score

        # --- 4. 融合排序 ---
        fused: list[tuple[str, float, dict[str, float]]] = []
        for mid, scores in candidate_scores.items():
            final_score = (
                scores["vector"] * fusion_weights["vector"]
                + scores["tag"] * fusion_weights["tag"]
                + scores["graph"] * fusion_weights["graph"]
            )
            # 只有向量命中，无标签/图谱加成 → 降权
            if scores["tag"] == 0 and scores["graph"] == 0:
                final_score *= 0.85
            fused.append((mid, final_score, dict(scores)))

        fused.sort(key=lambda x: x[1], reverse=True)

        # 构建结果（含分项分数）
        results: list[MemoryQueryResult] = []
        for mid, score, breakdown in fused[:20]:
            if mid in result_map:
                r = result_map[mid]
                r.similarity_score = score
                r.score_breakdown = breakdown
                results.append(r)
            else:
                entry = MemoryEntry(memory_id=mid)
                results.append(MemoryQueryResult(
                    entry=entry, similarity_score=score, score_breakdown=breakdown
                ))

        return results


# ============================================================
# 全局单例
# ============================================================

_tag_extractor: TagExtractor | None = None
_tag_index: TagIndex | None = None
_hybrid_retriever: HybridRetriever | None = None


def get_tag_extractor() -> TagExtractor:
    global _tag_extractor
    if _tag_extractor is None:
        _tag_extractor = TagExtractor()
    return _tag_extractor


def get_tag_index() -> TagIndex:
    global _tag_index
    if _tag_index is None:
        _tag_index = TagIndex()
    return _tag_index


def get_hybrid_retriever() -> HybridRetriever:
    global _hybrid_retriever
    if _hybrid_retriever is None:
        from memory.relation_graph import get_memory_graph
        _hybrid_retriever = HybridRetriever(get_tag_index(), get_memory_graph())
    return _hybrid_retriever
