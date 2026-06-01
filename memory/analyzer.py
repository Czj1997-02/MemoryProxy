"""记忆分析器：结构化分析对话内容，提取记忆要素

实现多种记忆方法：
- 联想记忆法（Associative Memory）：通过关键词、语义关联构建记忆网络
- 宫殿记忆法（Memory Palace）：通过层级路径组织记忆空间结构
- 聚类分析（Clustering）：基于 TF-IDF 和相似度对记忆进行分组
- 元关联图谱（Meta-Relation Graph）：多维度深层关系连接
- 多级抽象标签（Hierarchical Tags）：领域/主题/实体/特征四级标签
- 重要性评估：基于信息密度、情感强度、重复度等计算记忆权重
"""
from __future__ import annotations

import re
import json
from collections import Counter
from typing import Any

from memory.schema import MemoryEntry


# ---------- 关键词提取 ----------

# 中文停用词（精简版）
_STOP_WORDS: set[str] = {
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一",
    "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着",
    "没有", "看", "好", "自己", "这", "他", "她", "它", "们", "那", "些",
    "什么", "怎么", "如何", "为什么", "可以", "这个", "那个", "还是",
    "只是", "但是", "因为", "所以", "如果", "虽然", "而且", "然后",
    "啊", "吧", "呢", "吗", "哦", "嗯", "哈", "呀",
    "the", "a", "an", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "can", "shall",
    "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "and", "or", "but", "not", "this", "that", "it", "its",
}


def extract_keywords(text: str, top_n: int = 8) -> list[str]:
    """
    基于 TF-IDF 思想的关键词提取。

    策略：
    1. 分词（中英文混合简单切分）
    2. 去停用词
    3. 计算词频-逆文档频率（简化版：词频 × 词长权重）
    4. 返回 Top-N
    """
    if not text:
        return []

    # 简单分词：中文字符单字/词组，英文按空格
    chinese_words = re.findall(r"[\u4e00-\u9fff]{2,4}", text)
    english_words = re.findall(r"[a-zA-Z]{2,}", text)

    all_words = chinese_words + [w.lower() for w in english_words]

    # 去停用词
    filtered = [w for w in all_words if w.lower() not in _STOP_WORDS]

    # 计算词频
    word_freq = Counter(filtered)
    total = sum(word_freq.values()) or 1

    # TF-IDF 简化版：词频 × 词长权重（更长的词往往承载更多信息）
    scores: dict[str, float] = {}
    for word, freq in word_freq.items():
        tf = freq / total
        length_weight = min(len(word) / 3.0, 1.5)
        scores[word] = tf * length_weight

    sorted_words = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [w for w, _ in sorted_words[:top_n]]


# ---------- 摘要生成 ----------

def generate_summary(text: str, max_length: int = 200) -> str:
    """
    生成内容摘要。

    策略（离线规则版，不依赖 LLM）：
    1. 取前 N 个句子
    2. 如果有明显的结论性语句（包含"所以""因此""总结"等），优先保留
    3. 截断到 max_length
    """
    if not text:
        return ""

    sentences = re.split(r"(?<=[。！？.!?\n])", text)
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        return text[:max_length]

    conclusion_markers = ["所以", "因此", "总之", "总结", "综上", "结论", "关键", "重要"]

    conclusion_sentences = []
    other_sentences = []
    for s in sentences:
        if any(m in s for m in conclusion_markers):
            conclusion_sentences.append(s)
        else:
            other_sentences.append(s)

    summary_parts = other_sentences[:2] + conclusion_sentences
    summary = " ".join(summary_parts)
    if len(summary) > max_length:
        summary = summary[: max_length - 3] + "..."

    return summary


# ---------- 情感分析 ----------

_POSITIVE_WORDS: set[str] = {
    "好", "棒", "优秀", "喜欢", "开心", "高兴", "满意", "成功", "完美",
    "感谢", "赞", "厉害", "出色", "精彩", "快乐", "幸福", "美好",
    "great", "good", "excellent", "amazing", "wonderful", "happy",
    "love", "like", "best", "awesome", "fantastic", "perfect",
}
_NEGATIVE_WORDS: set[str] = {
    "差", "坏", "糟糕", "讨厌", "难过", "失望", "失败", "问题", "错误",
    "不行", "不能", "不好", "难受", "痛苦", "悲伤", "愤怒", "生气",
    "bad", "terrible", "awful", "hate", "worst", "poor", "sad",
    "angry", "wrong", "fail", "error", "problem",
}


def analyze_sentiment(text: str) -> tuple[str, float]:
    """基于词典的情感分析。返回 (sentiment_label, confidence)"""
    if not text:
        return ("neutral", 0.5)

    pos_count = sum(1 for w in _POSITIVE_WORDS if w in text.lower())
    neg_count = sum(1 for w in _NEGATIVE_WORDS if w in text.lower())

    total = pos_count + neg_count
    if total == 0:
        return ("neutral", 0.5)

    if pos_count > neg_count:
        confidence = pos_count / total
        return ("positive", min(confidence, 0.95))
    elif neg_count > pos_count:
        confidence = neg_count / total
        return ("negative", min(confidence, 0.95))
    else:
        return ("neutral", 0.5)


# ---------- 重要性评估 ----------

def evaluate_importance(
    text: str,
    sentiment_score: float,
    keywords: list[str],
    is_question: bool = False,
) -> float:
    """
    评估记忆重要性。

    考虑因素：
    - 信息密度（关键词数量 / 文本长度）
    - 情感强度（偏离中性程度）
    - 是否为提问（提问通常更重要）
    - 文本长度（过短或过长降权）
    - 数字/专有名词出现频率
    """
    if not text:
        return 0.0

    score = 0.5

    # 1. 信息密度
    density = len(keywords) / max(len(text), 1) * 100
    density_score = min(density / 5.0, 1.0)
    score += density_score * 0.15

    # 2. 情感强度
    sentiment_intensity = abs(sentiment_score - 0.5) * 2
    score += sentiment_intensity * 0.1

    # 3. 提问加权
    if is_question:
        score += 0.15

    # 4. 文本长度适中
    text_len = len(text)
    if 50 <= text_len <= 500:
        score += 0.1
    elif text_len < 20:
        score -= 0.1
    elif text_len > 2000:
        score -= 0.05

    # 5. 包含数字、专有名词
    if re.search(r"\d+", text):
        score += 0.05
    if re.search(r"[A-Z][a-z]+", text):
        score += 0.05

    return max(0.0, min(1.0, score))


# ---------- 记忆类型判断 ----------

def classify_memory_type(text: str) -> str:
    """判断记忆类型。"""
    procedural_markers = ["怎么做", "步骤", "方法", "流程", "如何", "怎样", "操作"]
    episodic_markers = ["什么时候", "当时", "那天", "事件", "经历", "发生", "记得"]
    factual_markers = ["据统计", "数据", "百分比", "数量", "日期", "价格"]

    if any(m in text for m in procedural_markers):
        return "procedural"
    if any(m in text for m in episodic_markers):
        return "episodic"
    if any(m in text for m in factual_markers) or len(re.findall(r"\d+", text)) > 3:
        return "factual"
    if any(m in text for m in ["是什么", "定义", "概念", "原理", "理论"]):
        return "semantic"

    return "semantic"


# ---------- 记忆宫殿路径生成 ----------

def generate_palace_path(
    text: str, keywords: list[str], memory_type: str, domain_tags: list[str] | None = None
) -> str:
    """
    生成记忆宫殿路径（层级分类）。

    优先使用领域标签构建路径：
    格式: /领域/子域/类型/主关键词
    """
    path_parts: list[str] = []

    # 使用领域标签作为顶层
    if domain_tags:
        path_parts.append(domain_tags[0])
        if len(domain_tags) > 1:
            path_parts.append(domain_tags[1])
    else:
        path_parts.append(memory_type)

    if path_parts and path_parts[0] != memory_type:
        path_parts.append(memory_type)

    if keywords:
        path_parts.append(keywords[0])
    if len(keywords) > 1:
        path_parts.append(keywords[1])

    return "/" + "/".join(path_parts)


# ---------- 联想关系构建（增强版：融入图谱边权重） ----------

def find_related_memories(
    current_keywords: list[str],
    existing_entries: list[MemoryEntry],
    current_tags: dict[str, list[str]] | None = None,
    max_relations: int = 5,
) -> list[str]:
    """
    基于关键词重叠 + 标签匹配查找关联记忆。

    参数:
        current_keywords: 当前记忆的关键词
        existing_entries: 已有的记忆条目列表
        current_tags: 当前记忆的标签
        max_relations: 最大关联数
    """
    current_set = set(current_keywords)
    scored: list[tuple[str, float]] = []

    for entry in existing_entries:
        if not entry.keywords:
            continue
        try:
            entry_keywords = set(json.loads(entry.keywords))
        except (json.JSONDecodeError, TypeError):
            entry_keywords = set(entry.keywords.split(","))

        # 关键词 Jaccard
        overlap = len(current_set & entry_keywords)
        union = len(current_set | entry_keywords)
        jaccard = overlap / union if union > 0 else 0

        # 标签匹配加分
        tag_bonus = 0.0
        if current_tags:
            try:
                entry_tags = json.loads(entry.tags)
            except (json.JSONDecodeError, TypeError):
                entry_tags = {}

            for category in ["entity", "topic", "domain"]:
                cur_cat = set(current_tags.get(category, []))
                entry_cat = set(entry_tags.get(category, []))
                cat_overlap = len(cur_cat & entry_cat)
                if cat_overlap > 0:
                    tag_bonus += cat_overlap * 0.15  # 每个共享标签 +0.15

        score = jaccard + min(tag_bonus, 0.5)
        if score > 0:
            scored.append((entry.memory_id, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [mid for mid, _ in scored[:max_relations]]


# ---------- 主分析函数（增强版：集成标签和元关联） ----------

async def analyze_content(
    content: str,
    user_id: str = "SYSTEM",
    existing_entries: list[MemoryEntry] | None = None,
) -> MemoryEntry:
    """
    分析对话内容，生成结构化记忆条目。

    参数:
        content: 原始文本内容
        user_id: 用户ID
        existing_entries: 已有记忆（用于联想关系构建）

    返回:
        结构化记忆条目
    """
    if existing_entries is None:
        existing_entries = []

    # 1. 提取关键词
    keywords = extract_keywords(content)

    # 2. 生成摘要
    summary = generate_summary(content)

    # 3. 情感分析
    sentiment, sentiment_score = analyze_sentiment(content)

    # 4. 判断记忆类型
    memory_type = classify_memory_type(content)

    # 5. 判断是否为提问
    is_question = "?" in content or "？" in content or "吗" in content

    # 6. 提取多级标签
    from memory.tag_system import get_tag_extractor
    tag_extractor = get_tag_extractor()
    tags = tag_extractor.extract(content, keywords, memory_type)

    # 7. 评估重要性（标签丰富度加分）
    importance = evaluate_importance(content, sentiment_score, keywords, is_question)
    # 标签越丰富越重要
    tag_count = sum(len(v) for v in tags.values())
    importance += min(tag_count * 0.02, 0.1)

    # 8. 生成记忆宫殿路径（使用领域标签）
    domain_tags = tags.get("domain", [])
    palace_path = generate_palace_path(content, keywords, memory_type, domain_tags)

    # 9. 查找关联记忆（使用标签增强）
    related_ids = find_related_memories(keywords, existing_entries, tags)

    # 10. 构建元数据
    metadata = {
        "char_count": len(content),
        "keyword_count": len(keywords),
        "is_question": is_question,
        "sentiment_score": sentiment_score,
        "tag_count": tag_count,
    }

    entry = MemoryEntry(
        user_id=user_id,
        content=content,
        summary=summary,
        keywords=json.dumps(keywords, ensure_ascii=False),
        memory_type=memory_type,
        importance=importance,
        related_ids=json.dumps(related_ids, ensure_ascii=False),
        memory_palace_path=palace_path,
        tags=json.dumps(tags, ensure_ascii=False),
        sentiment=sentiment,
        metadata=json.dumps(metadata, ensure_ascii=False),
    )

    return entry


# ---------- 查询标签提取（用于检索时从用户问题中提取标签） ----------

def extract_query_tags(query_text: str) -> dict[str, list[str]]:
    """
    从用户查询文本中提取标签，用于检索时的标签匹配。

    与 analyze_content 中的标签提取不同，这里更侧重于
    提取用户意图和查询目标。
    """
    from memory.tag_system import get_tag_extractor
    kw = extract_keywords(query_text, top_n=5)
    # 查询文本通常较短，类型默认为 semantic
    return get_tag_extractor().extract(query_text, kw, "semantic")
