"""内容分片器：将长文本按语义边界切分为可管理的片段"""
from __future__ import annotations

import re
from memory.config import get_config


class TextChunker:
    """
    智能文本分片器。

    策略：
    1. 优先按段落/句子边界切分
    2. 在 chunk_size 附近寻找最佳切分点
    3. 相邻分片之间有 overlap 重叠区域
    """

    # 切分优先级：段落 > 句子 > 逗号/分号 > 空格 > 强制切分
    SPLIT_PATTERNS = [
        (re.compile(r"\n\s*\n"), "paragraph"),       # 双换行（段落）
        (re.compile(r"(?<=[。！？.!?])\s*"), "sentence"),  # 句子结束
        (re.compile(r"(?<=[，,；;])\s*"), "clause"),  # 从句
        (re.compile(r"\s+"), "word"),                 # 空格
    ]

    def __init__(self, chunk_size: int | None = None, chunk_overlap: int | None = None):
        cfg = get_config()
        self.chunk_size = chunk_size or cfg.chunk_size
        self.chunk_overlap = chunk_overlap or cfg.chunk_overlap

    def chunk(self, text: str) -> list[str]:
        """将文本切分为多个分片"""
        if not text or not text.strip():
            return []

        if len(text) <= self.chunk_size:
            return [text]

        chunks: list[str] = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size

            if end >= len(text):
                chunks.append(text[start:].strip())
                break

            # 在当前窗口内寻找最佳切分点
            window = text[start:end]
            split_pos = self._find_best_split(window)

            if split_pos > 0:
                actual_end = start + split_pos
            else:
                # 找不到好的切分点，强制切分
                actual_end = end

            chunk_text = text[start:actual_end].strip()
            if chunk_text:
                chunks.append(chunk_text)

            # 下一段起点：当前终点 - overlap（确保不倒退、不越界）
            start = max(start + 1, actual_end - self.chunk_overlap)
            if start >= len(text):
                break

        return chunks

    def _find_best_split(self, window: str) -> int:
        """在窗口内找到最佳切分点，返回相对于窗口起始的位置"""
        # 从窗口末尾向前搜索
        for pattern, _name in self.SPLIT_PATTERNS:
            matches = list(pattern.finditer(window))
            if not matches:
                continue

            # 找最接近窗口末尾的匹配
            best = None
            for m in matches:
                pos = m.end()
                if pos <= len(window):
                    if best is None or pos > best:
                        best = pos

            # 至少保留 50% 的 chunk_size，否则用下一个模式
            if best is not None and best >= self.chunk_size * 0.5:
                return best

        return 0


def chunk_text(text: str) -> list[str]:
    """便捷函数：对文本进行分片"""
    return TextChunker().chunk(text)
