"""
请求体加工处理模块

负责：
- 提取 messages 内容
- 可选的请求体预处理
"""
from __future__ import annotations

import json


def _pretty_print(label: str, body: bytes):
    """美化打印请求体，中文正常显示"""
    print(f"[TREAT] {label} ({len(body)} bytes):")
    try:
        body_json = json.loads(body)
        print(json.dumps(body_json, ensure_ascii=False, indent=2))
    except (json.JSONDecodeError, UnicodeDecodeError):
        print(body.decode("utf-8", errors="replace"))
    except Exception:
        print("(二进制数据)")


def _extract_contents(data, results: list | None = None) -> list:
    """
    递归提取 OpenAI 协议请求体中所有的 content 字段。

    参数:
        data: JSON 解析后的 dict/list
        results: 收集结果的列表

    返回:
        所有 content 值的列表
    """
    if results is None:
        results = []

    if isinstance(data, dict):
        for key, value in data.items():
            if key == "content" and isinstance(value, str):
                results.append(value)
            elif isinstance(value, (dict, list)):
                _extract_contents(value, results)
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, (dict, list)):
                _extract_contents(item, results)

    return results


def extract_messages(body: bytes) -> list[dict]:
    """
    从请求体中提取 messages 列表。

    返回:
        messages 列表，格式 [{"role": "...", "content": "..."}, ...]
    """
    try:
        body_json = json.loads(body)
        messages = body_json.get("messages", [])
        return [
            {"role": m.get("role", "user"), "content": m.get("content", "")}
            for m in messages
            if isinstance(m, dict)
        ]
    except Exception:
        return []


def treat(body: bytes) -> bytes:
    """
    对请求体进行加工处理。

    当前功能：
    - 打印提取到的 content（调试用）
    - 保留原始请求不变（记忆注入由 main.py 完成）

    参数:
        body: 原始请求体（bytes）

    返回:
        加工后的请求体（bytes）
    """
    # 提取所有 content 内容（调试用）
    try:
        body_json = json.loads(body)
        contents = _extract_contents(body_json)
        if contents:
            print(f"[TREAT] 提取到 {len(contents)} 个 content:")
            for i, c in enumerate(contents):
                preview = c[:100] + "..." if len(c) > 100 else c
                print(f"  [{i}] {preview}")
    except Exception:
        pass

    # 当前不做修改，直接返回原始 body
    return body
