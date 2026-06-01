"""
记忆模块 - 网络请求转发服务（带记忆能力）

将请求原样转发到路径中指定的目标地址。
用法: 将原先发给 http://目标地址 的请求，改为发给 http://本服务地址/http://目标地址

例如:
  原始请求: POST http://model-api/v1/chat/completions
  转发请求: POST http://本服务地址/http://model-api/v1/chat/completions

记忆机制:
  - 通过请求头 MEMORY_USER 传递用户识别码（512字符以内）
  - 设置 MEMORY_USER 时只读取该用户 + SYSTEM 关联的记忆
  - 未设置时默认使用 SYSTEM 用户
  - 在转发对话请求时自动注入相关记忆，并在后台存储新记忆
"""
from __future__ import annotations

import asyncio
import os
import json
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request, Query
from fastapi.responses import Response, StreamingResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

# 加载 .env
from dotenv import load_dotenv
load_dotenv()

# 服务配置
SERVER_HOST = os.getenv("SERVER_HOST", "0.0.0.0")
SERVER_PORT = int(os.getenv("SERVER_PORT", "9917"))

# 记忆模块
from memory import get_memory_manager, MemoryManager
from utils.treat import treat, extract_messages

# httpx 客户端（连接池复用）
_client: httpx.AsyncClient | None = None


async def get_client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(300.0, connect=10.0),
            limits=httpx.Limits(max_keepalive_connections=20, max_connections=100),
        )
    return _client


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动时：初始化记忆管理器
    print("[MEMORY] 正在初始化记忆模块...")
    try:
        memory = get_memory_manager()
        print("[MEMORY] 记忆模块初始化完成")
    except Exception as e:
        print(f"[MEMORY] 初始化失败（将以无记忆模式运行）: {e}")

    yield

    # 关闭时：清理资源
    global _client
    if _client:
        await _client.aclose()
        _client = None


app = FastAPI(title="Memory Proxy", version="0.2.0", lifespan=lifespan)


def _extract_target_url(path: str) -> tuple[str, str]:
    """
    从请求路径中提取目标 URL 和剩余路径。
    路径格式: /http://host:port/剩余路径 或 /https://host/剩余路径

    返回: (target_base_url, remaining_path)
    """
    inner = path.lstrip("/")
    protocol_end = inner.find("://")
    if protocol_end == -1:
        raise ValueError(f"无法从路径中解析目标地址: {path}")

    path_start = inner.find("/", protocol_end + 3)
    if path_start == -1:
        target_base = inner
        remaining = "/"
    else:
        target_base = inner[:path_start]
        remaining = inner[path_start:]
    if not remaining.startswith("/"):
        remaining = "/" + remaining

    return target_base, remaining


def _get_memory_user(request: Request) -> str:
    """
    从请求头中提取 MEMORY_USER。

    规则：
    - 存在 MEMORY_USER 头且长度 <= 512 → 使用该值
    - 不存在或超长 → 默认 "SYSTEM"
    """
    user = request.headers.get("MEMORY_USER", "").strip()
    if user and len(user) <= 512:
        return user
    return "SYSTEM"


def _extract_llm_response(chunks: list[bytes], content_type: str) -> str | None:
    """
    从 LLM 响应中提取 assistant 的回复内容。

    支持：
    - 非流式 JSON 响应: choices[0].message.content
    - 流式 SSE 响应: 解析 data: 行中的 JSON，拼接 delta.content
    """
    raw = b"".join(chunks).decode("utf-8", errors="replace")

    # 检查是否为 SSE 流式响应
    if "text/event-stream" in content_type or raw.startswith("data:"):
        content_parts: list[str] = []
        for line in raw.split("\n"):
            line = line.strip()
            if line.startswith("data:"):
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                    choices = data.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta", {})
                        c = delta.get("content", "")
                        if not c:
                            # 兼容 reasoning_content（如 DeepSeek-R1）
                            c = delta.get("reasoning_content", "")
                        if c:
                            content_parts.append(c)
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
        if content_parts:
            return "".join(content_parts)
        return None

    # 非流式 JSON 响应
    try:
        data = json.loads(raw)
        choices = data.get("choices", [])
        if choices:
            message = choices[0].get("message", {})
            return message.get("content", None)
    except (json.JSONDecodeError, KeyError, IndexError):
        pass

    return None


def _store_with_llm_response(
    chunks: list[bytes],
    original_messages: list[dict[str, str]],
    memory_user: str,
    content_type: str,
) -> None:
    """
    从 LLM 响应中提取 assistant 回复，追加到 original_messages，
    然后触发后台异步记忆存储 + 写入时序表。

    流程：
    1. 先同步写入时序表，获取 timeline_ids
    2. 触发异步向量记忆存储，完成后自动回填时序表的 memory_ids 关联
    """
    try:
        assistant_content = _extract_llm_response(chunks, content_type)

        # 1) 写入时序表（同步），收集 row id
        from memory.timeline_store import get_timeline_store
        timeline = get_timeline_store()
        timeline_ids: list[int] = []
        for msg in original_messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if content.strip():
                row_id = timeline.append(memory_user, role, content)
                timeline_ids.append(row_id)
        if assistant_content and assistant_content.strip():
            row_id = timeline.append(memory_user, "assistant", assistant_content)
            timeline_ids.append(row_id)

        # 2) 触发向量记忆存储（传入 timeline_ids 用于回填关联）
        memory = get_memory_manager()
        if assistant_content and assistant_content.strip():
            full_messages = list(original_messages)
            full_messages.append({"role": "assistant", "content": assistant_content})
            from memory.config import get_config
            cfg = get_config()
            if cfg.async_store:
                memory.store_background(full_messages, user_id=memory_user, timeline_ids=timeline_ids)
            else:
                asyncio.create_task(memory.store(full_messages, user_id=memory_user, timeline_ids=timeline_ids))
            print(f"[MEMORY] 已触发后台记忆存储（含 LLM 回复, user={memory_user}, "
                  f"assistant_len={len(assistant_content)}）")
        else:
            memory.store_background(original_messages, user_id=memory_user, timeline_ids=timeline_ids)
            print(f"[MEMORY] 已触发后台记忆存储（仅原始对话, user={memory_user}）")
    except Exception as e:
        print(f"[MEMORY] 记忆存储触发失败: {e}")


@app.get("/favicon.ico")
async def favicon():
    """返回网站图标"""
    from fastapi.responses import FileResponse
    favicon_path = os.path.join(os.path.dirname(__file__), "favicon.ico")
    return FileResponse(favicon_path, media_type="image/x-icon")


@app.get("/health")
async def health():
    """健康检查"""
    return {
        "status": "ok",
        "memory_module": "active",
    }


@app.get("/memory/stats")
async def memory_stats(request: Request):
    """
    获取指定用户的记忆统计信息。

    可通过查询参数 ?user_id=xxx 指定用户。
    """
    user_id = request.query_params.get("user_id", "SYSTEM")
    memory = get_memory_manager()

    try:
        results = await memory._get_recent_entries(user_id, limit=1000)
        memory_types = {}
        for r in results:
            t = r.memory_type
            memory_types[t] = memory_types.get(t, 0) + 1

        return {
            "user_id": user_id,
            "total_memories": len(results),
            "memory_types": memory_types,
        }
    except Exception as e:
        return {
            "user_id": user_id,
            "error": str(e),
        }


@app.delete("/memory/clear")
async def memory_clear(request: Request):
    """
    清除指定用户的记忆。

    可通过查询参数 ?user_id=xxx 指定用户。
    需要确认参数 ?confirm=yes。
    """
    user_id = request.query_params.get("user_id", "SYSTEM")
    confirm = request.query_params.get("confirm", "")

    if confirm != "yes":
        return {
            "error": "请添加 ?confirm=yes 确认清除操作",
            "user_id": user_id,
        }

    from memory.vector_store import get_vector_store
    from memory.timeline_store import get_timeline_store
    from memory.tag_system import get_tag_index
    from memory.relation_graph import get_memory_graph

    store = get_vector_store()
    v_count = store.delete_by_user(user_id)

    timeline = get_timeline_store()
    t_count = timeline.delete_by_user(user_id)

    # 清除内存中的标签索引和图谱
    try:
        get_tag_index().clear()
        get_memory_graph().clear()
        print(f"[MEMORY] 已清除内存索引（标签+图谱）")
    except Exception:
        pass

    return {
        "status": "ok",
        "user_id": user_id,
        "deleted_vector_memories": v_count,
        "deleted_timeline_records": t_count,
    }


# ============================================================
# 时序对话 API
# ============================================================

@app.get("/api/timeline")
async def api_timeline(
    memory_user: str = Query("SYSTEM", description="用户标识"),
    before_id: int | None = Query(None, description="上一页最后一条记录的 ID"),
    before_time: float | None = Query(None, description="上一页最后一条记录的时间戳"),
    role: str | None = Query(None, description="按角色过滤: user/assistant/system"),
    page_size: int = Query(20, ge=1, le=100, description="每页数量"),
):
    """
    分页查询对话时间线。

    按时间倒序返回，支持基于游标的分页（传入上一页最后一条的 id 和 created_at）。
    """
    from memory.timeline_store import get_timeline_store
    timeline = get_timeline_store()

    records = timeline.query(
        memory_user=memory_user,
        before_id=before_id,
        before_time=before_time,
        role=role,
        page_size=page_size,
    )

    total = timeline.count(memory_user, role=role)

    return {
        "memory_user": memory_user,
        "total": total,
        "page_size": page_size,
        "records": records,
        "has_more": len(records) == page_size,
        # 下一页游标
        "next_cursor": {
            "before_id": records[-1]["id"] if records else None,
            "before_time": records[-1]["created_at"] if records else None,
        } if records else None,
    }


# ============================================================
# 前端页面
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def index():
    """对话前端页面"""
    import os as _os
    index_path = _os.path.join(_os.path.dirname(__file__), "static", "index.html")
    if _os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    return HTMLResponse("<h1>static/index.html not found</h1>", status_code=404)


@app.api_route(
    "/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"],
)
async def proxy(request: Request, path: str):
    """
    核心转发逻辑（带记忆注入）：

    1. 从请求路径解析目标地址
    2. 如果是对话接口，执行记忆读取（Recall）
    3. 将相关记忆注入到请求的 messages 中
    4. 转发请求并流式返回响应
    5. 后台异步执行记忆存储（Store）
    """
    full_path = request.url.path

    # 解析目标地址
    try:
        target_base, remaining_path = _extract_target_url(full_path)
    except ValueError as e:
        return Response(content=str(e), status_code=400)

    # 拼接完整目标 URL
    target_url = f"{target_base}{remaining_path}"
    if request.url.query:
        target_url = f"{target_url}?{request.url.query.decode()}"

    # 准备转发 headers（过滤 hop-by-hop）
    hop_by_hop = {
        "host", "connection", "transfer-encoding", "te", "upgrade",
        "keep-alive", "proxy-connection", "proxy-authenticate", "proxy-authorization",
    }
    forward_headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in hop_by_hop
    }

    # 读取请求体（只读一次）
    body = await request.body()

    # ---------- 记忆处理：请求阶段（Recall + 注入）----------
    is_chat = remaining_path.rstrip("/").endswith("/chat/completions")
    memory_user = _get_memory_user(request)
    original_messages: list[dict[str, str]] = []  # 原始对话（用于后续存储）
    has_memory = False

    if body and is_chat:
        try:
            body_json = json.loads(body)
            messages = body_json.get("messages", [])

            # 保存原始 messages 副本（不含记忆注入的 system 消息）
            original_messages = [
                {"role": m.get("role", "user"), "content": m.get("content", "")}
                for m in messages
                if isinstance(m, dict)
            ]

            # 记忆读取（使用原始 messages 进行检索）
            memory = get_memory_manager()
            recall_results = await memory.recall(messages, user_id=memory_user)

            if recall_results:
                # 格式化记忆上下文并注入到 messages 中
                memory_context = memory.format_memory_context(recall_results)
                if memory_context:
                    memory_system_msg = {
                        "role": "system",
                        "content": (
                            "以下是用户的相关历史记忆，请在回答时参考这些信息：\n\n"
                            f"{memory_context}\n\n"
                            "请基于以上记忆信息，结合当前对话给出回答。"
                            "如果记忆信息与当前问题无关，请忽略。"
                        ),
                    }
                    # 找到最后一个 system 消息的位置，在其后插入记忆上下文
                    insert_pos = 0
                    for i, msg in enumerate(messages):
                        if msg.get("role") == "system":
                            insert_pos = i + 1
                    messages.insert(insert_pos, memory_system_msg)
                    body_json["messages"] = messages
                    body = json.dumps(body_json, ensure_ascii=False).encode("utf-8")
                    forward_headers["content-length"] = str(len(body))
                    print(f"[MEMORY] 已注入 {len(recall_results)} 条记忆到对话中")

            has_memory = True

        except Exception as e:
            import traceback
            print(f"[MEMORY] 记忆处理异常: {e}")
            traceback.print_exc()
            # 记忆处理失败不影响转发，body 保持原样
    elif body:
        # 非对话请求，仅做调试日志打印
        treat(body)
    # ---------- 请求阶段结束 ----------

    client = await get_client()

    try:
        req = client.build_request(
            method=request.method,
            url=target_url,
            headers=forward_headers,
            content=body,
        )
        resp = await client.send(req, stream=True)

        resp_headers = dict(resp.headers)
        for h in ("transfer-encoding", "connection", "keep-alive"):
            resp_headers.pop(h, None)

        content_type = resp_headers.get("content-type", "")

        is_stream = (
            "text/event-stream" in content_type
            or resp_headers.get("x-accel-buffering") == "no"
        )

        if is_stream:
            # 流式响应：收集完整内容后异步存储
            collected_chunks: list[bytes] = []

            async def stream_response():
                try:
                    async for chunk in resp.aiter_bytes():
                        collected_chunks.append(chunk)
                        yield chunk
                finally:
                    await resp.aclose()
                    # 流式响应结束后，提取 assistant 内容并后台存储
                    if has_memory and original_messages:
                        _store_with_llm_response(
                            collected_chunks, original_messages, memory_user, content_type
                        )

            return StreamingResponse(
                stream_response(),
                status_code=resp.status_code,
                headers=resp_headers,
                media_type=content_type or None,
            )
        else:
            resp_body = await resp.aread()
            await resp.aclose()

            # 非流式响应：提取 assistant 内容并后台存储
            if has_memory and original_messages:
                _store_with_llm_response(
                    [resp_body], original_messages, memory_user, content_type
                )

            return Response(
                content=resp_body,
                status_code=resp.status_code,
                headers=resp_headers,
                media_type=content_type or None,
            )

    except httpx.ConnectError:
        print(f"[ERROR] 无法连接到目标服务器: {target_url}")
        return Response(
            content=f'{{"error": "无法连接到目标服务器: {target_url}"}}',
            status_code=502,
            media_type="application/json",
        )
    except httpx.TimeoutException:
        print(f"[ERROR] 目标服务器响应超时: {target_url}")
        return Response(
            content='{"error": "目标服务器响应超时"}',
            status_code=504,
            media_type="application/json",
        )
    except Exception as e:
        import traceback
        print(f"[ERROR] 转发异常: {target_url}")
        traceback.print_exc()
        return Response(
            content=f'{{"error": "转发异常: {str(e)}"}}',
            status_code=500,
            media_type="application/json",
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=SERVER_HOST,
        port=SERVER_PORT,
        reload=True,
    )
