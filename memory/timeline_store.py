"""时序记忆存储（支持 SQLite / MySQL 双后端）

记录对话的完整时间线，支持按用户、角色、时间范围分页查询。
与向量存储（Milvus）配合使用：Milvus 负责语义检索，SQLite/MySQL 负责时序查询。

通过环境变量 TIMELINE_DB_TYPE 选择后端:
  - sqlite（默认）: 本地文件数据库，零配置
  - mysql: 远程 MySQL 数据库，需配置连接信息

MySQL 表结构:
  CREATE TABLE chat_timeline (
      id          BIGINT PRIMARY KEY AUTO_INCREMENT,
      memory_user VARCHAR(512) NOT NULL,   -- MEMORY_USER 标识
      role        VARCHAR(32)  NOT NULL,   -- user / assistant / system
      content     MEDIUMTEXT   NOT NULL,   -- 消息内容
      memory_ids  VARCHAR(4096) DEFAULT '',-- 关联的向量记忆 ID（逗号分隔）
      created_at  DOUBLE       NOT NULL    -- Unix 时间戳（秒）
  ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

SQLite 表结构:
  CREATE TABLE chat_timeline (
      id          INTEGER PRIMARY KEY AUTOINCREMENT,
      memory_user TEXT    NOT NULL,
      role        TEXT    NOT NULL,
      content     TEXT    NOT NULL,
      memory_ids  TEXT    DEFAULT '',
      created_at  REAL    NOT NULL
  );

索引:
  - idx_timeline_user_time: (memory_user, created_at DESC) — 分页查询核心索引
"""
from __future__ import annotations

import os
import threading
import time
from abc import ABC, abstractmethod
from typing import Any

from memory.config import get_config


# ============================================================
# SQL 定义
# ============================================================

# MySQL DDL（使用 BIGINT 自增主键，MEDIUMTEXT 存内容）
_MYSQL_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS chat_timeline (
    id          BIGINT PRIMARY KEY AUTO_INCREMENT,
    memory_user VARCHAR(512) NOT NULL,
    role        VARCHAR(32)  NOT NULL,
    content     MEDIUMTEXT   NOT NULL,
    memory_ids  VARCHAR(4096) DEFAULT '',
    created_at  DOUBLE       NOT NULL,
    INDEX idx_timeline_user_time (memory_user, created_at DESC)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""

# SQLite DDL
_SQLITE_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS chat_timeline (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_user TEXT    NOT NULL,
    role        TEXT    NOT NULL,
    content     TEXT    NOT NULL,
    memory_ids  TEXT    DEFAULT '',
    created_at  REAL    NOT NULL
);
"""

_SQLITE_CREATE_INDEX = """
CREATE INDEX IF NOT EXISTS idx_timeline_user_time
    ON chat_timeline(memory_user, created_at DESC);
"""


# ============================================================
# 抽象基类
# ============================================================

class _BaseTimelineStore(ABC):
    """时序存储抽象基类，定义统一接口"""

    @abstractmethod
    def append(
        self,
        memory_user: str,
        role: str,
        content: str,
        memory_ids: list[str] | None = None,
        created_at: float | None = None,
    ) -> int:
        """追加一条对话记录，返回新记录 ID"""
        ...

    @abstractmethod
    def append_batch(
        self,
        messages: list[dict[str, Any]],
        memory_user: str,
        memory_ids: list[str] | None = None,
    ) -> list[int]:
        """批量追加对话记录，返回新记录 ID 列表"""
        ...

    @abstractmethod
    def query(
        self,
        memory_user: str,
        before_id: int | None = None,
        before_time: float | None = None,
        role: str | None = None,
        page_size: int = 20,
    ) -> list[dict[str, Any]]:
        """分页查询对话记录（按时间倒序）"""
        ...

    @abstractmethod
    def count(self, memory_user: str, role: str | None = None) -> int:
        """统计指定用户的对话记录数"""
        ...

    @abstractmethod
    def delete_by_user(self, memory_user: str) -> int:
        """删除指定用户的所有对话记录"""
        ...

    @abstractmethod
    def update_memory_ids(self, timeline_ids: list[int], memory_ids: list[str]) -> None:
        """回填时序记录的 memory_ids 关联字段"""
        ...


# ============================================================
# SQLite 实现
# ============================================================

_SQLITE_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "timeline.db")


class SqliteTimelineStore(_BaseTimelineStore):
    """时序对话存储（基于 SQLite，线程安全）"""

    def __init__(self) -> None:
        os.makedirs(os.path.dirname(_SQLITE_DB_PATH), exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _get_conn(self):
        """获取当前线程的数据库连接（每个线程独立连接）"""
        import sqlite3
        conn = sqlite3.connect(_SQLITE_DB_PATH)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        """初始化数据库表结构"""
        conn = self._get_conn()
        try:
            conn.execute(_SQLITE_CREATE_TABLE)
            conn.execute(_SQLITE_CREATE_INDEX)
            conn.commit()
        finally:
            conn.close()

    # ---------- 写入 ----------

    def append(
        self,
        memory_user: str,
        role: str,
        content: str,
        memory_ids: list[str] | None = None,
        created_at: float | None = None,
    ) -> int:
        if created_at is None:
            created_at = time.time()

        conn = self._get_conn()
        try:
            with self._lock:
                cursor = conn.execute(
                    "INSERT INTO chat_timeline (memory_user, role, content, memory_ids, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (memory_user, role, content, ",".join(memory_ids) if memory_ids else "", created_at),
                )
                conn.commit()
                return cursor.lastrowid or 0
        finally:
            conn.close()

    def append_batch(
        self,
        messages: list[dict[str, Any]],
        memory_user: str,
        memory_ids: list[str] | None = None,
    ) -> list[int]:
        if not messages:
            return []

        now = time.time()
        ids: list[int] = []
        ids_str = ",".join(memory_ids) if memory_ids else ""

        conn = self._get_conn()
        try:
            with self._lock:
                for msg in messages:
                    role = msg.get("role", "user")
                    content = msg.get("content", "")
                    if not content or not isinstance(content, str):
                        continue
                    cursor = conn.execute(
                        "INSERT INTO chat_timeline (memory_user, role, content, memory_ids, created_at) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (memory_user, role, content, ids_str, now),
                    )
                    ids.append(cursor.lastrowid or 0)
                    now += 0.001
                conn.commit()
        finally:
            conn.close()

        return ids

    # ---------- 查询 ----------

    def query(
        self,
        memory_user: str,
        before_id: int | None = None,
        before_time: float | None = None,
        role: str | None = None,
        page_size: int = 20,
    ) -> list[dict[str, Any]]:
        conn = self._get_conn()
        try:
            conditions = ["memory_user = ?"]
            params: list[Any] = [memory_user]

            if before_id is not None and before_time is not None:
                conditions.append("(created_at < ? OR (created_at = ? AND id < ?))")
                params.extend([before_time, before_time, before_id])
            elif before_id is not None:
                conditions.append("id < ?")
                params.append(before_id)
            elif before_time is not None:
                conditions.append("created_at < ?")
                params.append(before_time)

            if role:
                conditions.append("role = ?")
                params.append(role)

            where = " AND ".join(conditions)
            sql = (
                f"SELECT id, memory_user, role, content, memory_ids, created_at "
                f"FROM chat_timeline WHERE {where} "
                f"ORDER BY created_at DESC, id DESC LIMIT ?"
            )
            params.append(page_size)

            rows = conn.execute(sql, params).fetchall()
            return [
                {
                    "id": r[0],
                    "memory_user": r[1],
                    "role": r[2],
                    "content": r[3],
                    "memory_ids": r[4].split(",") if r[4] else [],
                    "created_at": r[5],
                }
                for r in rows
            ]
        finally:
            conn.close()

    def count(self, memory_user: str, role: str | None = None) -> int:
        conn = self._get_conn()
        try:
            if role:
                row = conn.execute(
                    "SELECT COUNT(*) FROM chat_timeline WHERE memory_user = ? AND role = ?",
                    (memory_user, role),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) FROM chat_timeline WHERE memory_user = ?",
                    (memory_user,),
                ).fetchone()
            return row[0] if row else 0
        finally:
            conn.close()

    def delete_by_user(self, memory_user: str) -> int:
        conn = self._get_conn()
        try:
            with self._lock:
                cursor = conn.execute(
                    "DELETE FROM chat_timeline WHERE memory_user = ?",
                    (memory_user,),
                )
                conn.commit()
                return cursor.rowcount
        finally:
            conn.close()

    def update_memory_ids(self, timeline_ids: list[int], memory_ids: list[str]) -> None:
        if not timeline_ids or not memory_ids:
            return

        ids_str = ",".join(memory_ids)
        placeholders = ",".join("?" * len(timeline_ids))

        conn = self._get_conn()
        try:
            with self._lock:
                conn.execute(
                    f"UPDATE chat_timeline SET memory_ids = ? WHERE id IN ({placeholders})",
                    [ids_str] + list(timeline_ids),
                )
                conn.commit()
        finally:
            conn.close()


# ============================================================
# MySQL 实现
# ============================================================

class MysqlTimelineStore(_BaseTimelineStore):
    """时序对话存储（基于 MySQL / PyMySQL，线程安全）"""

    def __init__(self) -> None:
        cfg = get_config()
        self._host = cfg.timeline_mysql_host
        self._port = cfg.timeline_mysql_port
        self._user = cfg.timeline_mysql_user
        self._password = cfg.timeline_mysql_password
        self._database = cfg.timeline_mysql_database
        self._lock = threading.Lock()
        # 连接池（每个线程独立连接）
        self._local = threading.local()
        self._init_db()

    def _get_conn(self):
        """获取当前线程的 MySQL 连接（自动重连检测）"""
        import pymysql
        if hasattr(self._local, "conn") and self._local.conn is not None:
            try:
                self._local.conn.ping(reconnect=True)
            except Exception:
                self._local.conn = None

        if not hasattr(self._local, "conn") or self._local.conn is None:
            try:
                self._local.conn = pymysql.connect(
                    host=self._host,
                    port=self._port,
                    user=self._user,
                    password=self._password,
                    database=self._database,
                    charset="utf8mb4",
                    autocommit=False,
                )
            except pymysql.err.OperationalError as e:
                raise RuntimeError(f"MySQL 连接失败 ({self._host}:{self._port}/{self._database}): {e}")
        return self._local.conn

    def _init_db(self) -> None:
        """初始化数据库和表结构"""
        import pymysql
        # 先不指定 database，连接后创建数据库
        try:
            conn = pymysql.connect(
                host=self._host,
                port=self._port,
                user=self._user,
                password=self._password,
                charset="utf8mb4",
                autocommit=True,
            )
            cursor = conn.cursor()
            cursor.execute(
                f"CREATE DATABASE IF NOT EXISTS `{self._database}` "
                f"DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
            cursor.close()
            conn.close()
            print(f"[TIMELINE] MySQL 数据库已就绪: {self._database}")
        except Exception as e:
            print(f"[TIMELINE] MySQL 数据库创建失败: {e}")
            return

        # 创建表
        conn = self._get_conn()
        try:
            with self._lock:
                cursor = conn.cursor()
                cursor.execute(_MYSQL_CREATE_TABLE)
                conn.commit()
                cursor.close()
                print(f"[TIMELINE] MySQL 表已就绪: chat_timeline")
        except Exception as e:
            print(f"[TIMELINE] MySQL 表创建失败: {e}")
            if conn:
                try:
                    conn.rollback()
                except Exception:
                    pass

    # ---------- 写入 ----------

    def append(
        self,
        memory_user: str,
        role: str,
        content: str,
        memory_ids: list[str] | None = None,
        created_at: float | None = None,
    ) -> int:
        if created_at is None:
            created_at = time.time()

        conn = self._get_conn()
        try:
            with self._lock:
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO chat_timeline (memory_user, role, content, memory_ids, created_at) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    (memory_user, role, content, ",".join(memory_ids) if memory_ids else "", created_at),
                )
                conn.commit()
                return cursor.lastrowid or 0
        except Exception:
            if conn:
                try:
                    conn.rollback()
                except Exception:
                    pass
            raise

    def append_batch(
        self,
        messages: list[dict[str, Any]],
        memory_user: str,
        memory_ids: list[str] | None = None,
    ) -> list[int]:
        if not messages:
            return []

        now = time.time()
        ids: list[int] = []
        ids_str = ",".join(memory_ids) if memory_ids else ""

        conn = self._get_conn()
        cursor = None
        try:
            with self._lock:
                cursor = conn.cursor()
                for msg in messages:
                    role = msg.get("role", "user")
                    content = msg.get("content", "")
                    if not content or not isinstance(content, str):
                        continue
                    cursor.execute(
                        "INSERT INTO chat_timeline (memory_user, role, content, memory_ids, created_at) "
                        "VALUES (%s, %s, %s, %s, %s)",
                        (memory_user, role, content, ids_str, now),
                    )
                    ids.append(cursor.lastrowid or 0)
                    now += 0.001
                conn.commit()
        except Exception:
            if conn:
                try:
                    conn.rollback()
                except Exception:
                    pass
            raise
        finally:
            if cursor:
                try:
                    cursor.close()
                except Exception:
                    pass

        return ids

    # ---------- 查询 ----------

    def query(
        self,
        memory_user: str,
        before_id: int | None = None,
        before_time: float | None = None,
        role: str | None = None,
        page_size: int = 20,
    ) -> list[dict[str, Any]]:
        conn = self._get_conn()
        try:
            conditions = ["memory_user = %s"]
            params: list[Any] = [memory_user]

            if before_id is not None and before_time is not None:
                conditions.append("(created_at < %s OR (created_at = %s AND id < %s))")
                params.extend([before_time, before_time, before_id])
            elif before_id is not None:
                conditions.append("id < %s")
                params.append(before_id)
            elif before_time is not None:
                conditions.append("created_at < %s")
                params.append(before_time)

            if role:
                conditions.append("role = %s")
                params.append(role)

            where = " AND ".join(conditions)
            sql = (
                f"SELECT id, memory_user, role, content, memory_ids, created_at "
                f"FROM chat_timeline WHERE {where} "
                f"ORDER BY created_at DESC, id DESC LIMIT %s"
            )
            params.append(page_size)

            cursor = conn.cursor()
            cursor.execute(sql, params)
            rows = cursor.fetchall()
            cursor.close()
            return [
                {
                    "id": r[0],
                    "memory_user": r[1],
                    "role": r[2],
                    "content": r[3],
                    "memory_ids": r[4].split(",") if r[4] else [],
                    "created_at": float(r[5]),
                }
                for r in rows
            ]
        except Exception:
            raise

    def count(self, memory_user: str, role: str | None = None) -> int:
        conn = self._get_conn()
        try:
            cursor = conn.cursor()
            if role:
                cursor.execute(
                    "SELECT COUNT(*) FROM chat_timeline WHERE memory_user = %s AND role = %s",
                    (memory_user, role),
                )
            else:
                cursor.execute(
                    "SELECT COUNT(*) FROM chat_timeline WHERE memory_user = %s",
                    (memory_user,),
                )
            row = cursor.fetchone()
            cursor.close()
            return row[0] if row else 0
        except Exception:
            raise

    def delete_by_user(self, memory_user: str) -> int:
        conn = self._get_conn()
        try:
            with self._lock:
                cursor = conn.cursor()
                cursor.execute(
                    "DELETE FROM chat_timeline WHERE memory_user = %s",
                    (memory_user,),
                )
                conn.commit()
                rowcount = cursor.rowcount
                cursor.close()
                return rowcount
        except Exception:
            if conn:
                try:
                    conn.rollback()
                except Exception:
                    pass
            raise

    def update_memory_ids(self, timeline_ids: list[int], memory_ids: list[str]) -> None:
        if not timeline_ids or not memory_ids:
            return

        ids_str = ",".join(memory_ids)
        placeholders = ",".join("%s" for _ in timeline_ids)

        conn = self._get_conn()
        try:
            with self._lock:
                cursor = conn.cursor()
                cursor.execute(
                    f"UPDATE chat_timeline SET memory_ids = %s WHERE id IN ({placeholders})",
                    [ids_str] + list(timeline_ids),
                )
                conn.commit()
                cursor.close()
        except Exception:
            if conn:
                try:
                    conn.rollback()
                except Exception:
                    pass
            raise


# ============================================================
# 工厂函数
# ============================================================

def _create_timeline_store() -> _BaseTimelineStore:
    """根据配置创建合适的时序存储后端"""
    cfg = get_config()
    db_type = cfg.timeline_db_type

    if db_type == "mysql":
        try:
            store = MysqlTimelineStore()
            print(f"[TIMELINE] 使用 MySQL 后端: "
                  f"{cfg.timeline_mysql_host}:{cfg.timeline_mysql_port}/{cfg.timeline_mysql_database}")
            return store
        except Exception as e:
            print(f"[TIMELINE] MySQL 初始化失败，回退到 SQLite: {e}")
            # 回退到 SQLite
    else:
        print(f"[TIMELINE] 使用 SQLite 后端: data/timeline.db")

    return SqliteTimelineStore()


# ============================================================
# 全局单例
# ============================================================

_timeline_store: _BaseTimelineStore | None = None


def get_timeline_store() -> _BaseTimelineStore:
    """获取 TimelineStore 全局单例"""
    global _timeline_store
    if _timeline_store is None:
        _timeline_store = _create_timeline_store()
    return _timeline_store
