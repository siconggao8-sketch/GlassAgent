"""
长期记忆模块 — SQLite + sqlite-vec 向量检索 + FTS5 BM25 + RRF 混合检索。

架构：
- 每轮对话按 turn 分组，调用远程 embedding API 生成向量
- 向量 + 文本存入 SQLite 的 vec0 虚拟表（与 LangGraph state 共用同一文件）
- 同步写入 FTS5 全文索引表，用于 BM25 关键词匹配
- 检索时：语义（vec0 ANN）+ 关键词（FTS5 BM25）→ RRF 融合排序
- 三区记忆：固定偏好 (user_profile.md) / 短期 (SQLite) / 长期 (本模块)
"""

import os
import sqlite3
import sqlite_vec
import numpy as np
from datetime import datetime
from typing import List, Dict, Any, Optional

from langchain_core.messages import BaseMessage, HumanMessage

TABLE_NAME = "long_term_memory"      # vec0 向量表
EMBEDDING_DIM = 1024
RRF_K = 60                           # RRF 融合常数
MAX_TURN_CHARS = 4000                # 单轮最大字符数，超出则头尾保留、中间省略


def _group_into_turns(messages: List[BaseMessage]) -> List[List[BaseMessage]]:
    """
    将消息列表按轮次分组。每个 turn 从一个 HumanMessage 开始，
    到下一个 HumanMessage 之前结束。
    """
    non_system_msgs = [m for m in messages if m.type != "system"]

    turns: List[List[BaseMessage]] = []
    current_turn: List[BaseMessage] = []

    for msg in non_system_msgs:
        if isinstance(msg, HumanMessage):
            if current_turn:
                turns.append(current_turn)
            current_turn = [msg]
        else:
            if current_turn:
                current_turn.append(msg)

    if current_turn:
        turns.append(current_turn)

    return turns


class LongTermMemory:
    """SQLite + sqlite-vec 长期记忆管理器"""

    def __init__(self, db_path: str):
        self._db_path = db_path
        self._enabled = True

        # ── 初始化 embedding 客户端 ──
        try:
            from openai import OpenAI

            emb_key = os.getenv("EMBEDDING_API_KEY", "")
            emb_base = os.getenv("EMBEDDING_API_BASE", "")
            emb_model = os.getenv("EMBEDDING_MODEL", "")

            if not emb_key:
                emb_key = os.getenv("OPENAI_API_KEY", "")
            if not emb_base:
                emb_base = os.getenv("OPENAI_API_BASE", "")
            if not emb_model:
                provider = os.getenv("DEFAULT_PROVIDER", "")
                if provider in ("aliyun", "dashscope"):
                    emb_model = "text-embedding-v4"
                else:
                    emb_model = "text-embedding-3-small"

            if not emb_key or emb_key == "sk-your-api-key-here":
                raise ValueError("未配置 embedding API key")

            self._emb_client = OpenAI(api_key=emb_key, base_url=emb_base)
            self._emb_model = emb_model

            # 快速连通性验证
            self._embed(["test"])

            # ── 初始化 SQLite + sqlite-vec ──
            self._init_db()

            print(f" [OK] 长期记忆已启用 (模型: {emb_model}, 存储: {db_path})")

        except Exception as e:
            self._enabled = False
            self._emb_client = None
            print(f" [WARN] 长期记忆不可用: {e}")
            print(f" [WARN] Agent 正常运行，但不会存储和检索历史记忆")

    def _init_db(self):
        """初始化 vec0 向量表"""
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.enable_load_extension(True)
        sqlite_vec.load(self._conn)

        self._conn.execute(f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS {TABLE_NAME} USING vec0(
                embedding float[{EMBEDDING_DIM}] distance_metric=cosine,
                thread_id TEXT,
                created_at TEXT,
                msg_count INTEGER,
                +text TEXT
            )
        """)
        self._conn.commit()

    def _get_conn(self) -> sqlite3.Connection:
        """获取连接，断线自动重连"""
        try:
            self._conn.execute("SELECT 1")
        except sqlite3.ProgrammingError:
            self._init_db()
        return self._conn

    def _embed(self, texts: List[str]) -> List[np.ndarray]:
        """调用 embedding API，返回 numpy float32 向量列表"""
        resp = self._emb_client.embeddings.create(
            model=self._emb_model, input=texts,
        )
        return [np.array(d.embedding, dtype=np.float32) for d in resp.data]

    # ═══════════════════════════════════════════════
    # 核心接口
    # ═══════════════════════════════════════════════

    def add_turns(
        self, turns: List[List[BaseMessage]], thread_id: str
    ) -> int:
        """持久化一组对话轮次。返回实际存入数量。"""
        if not self._enabled or not turns:
            return 0

        texts = []
        metas = []
        for turn in turns:
            text = self._format_turn(turn)
            if not text.strip():
                continue
            texts.append(text)
            metas.append({
                "thread_id": thread_id,
                "created_at": datetime.now().isoformat(),
                "msg_count": len(turn),
            })

        if not texts:
            return 0

        try:
            embeddings = self._embed(texts)
        except Exception:
            return 0

        conn = self._get_conn()
        for text, emb, meta in zip(texts, embeddings, metas):
            blob = sqlite_vec.serialize_float32(emb)
            conn.execute(
                f"INSERT INTO {TABLE_NAME} (embedding, thread_id, created_at, msg_count, text) "
                f"VALUES (?, ?, ?, ?, ?)",
                (blob, meta["thread_id"], meta["created_at"], meta["msg_count"], text),
            )
        conn.commit()
        return len(texts)

    def retrieve(
        self, query: str, thread_id: str, top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """
        混合检索（RRF 融合）：语义向量 + 关键词精确匹配。

        通道1: vec0 ANN 语义检索 — 理解意图，召回语义相近的对话
        通道2: LIKE 关键词匹配 — 精确命中包含关键词的历史记录
        两路结果通过 RRF (Reciprocal Rank Fusion) 合并排序

        Args:
            query: 查询文本
            thread_id: 会话隔离
            top_k: 返回上限

        Returns:
            结果列表，每项含 text, timestamp, similarity, kw_matched, rrf_score
        """
        if not self._enabled or not query.strip():
            return []

        conn = self._get_conn()
        pool_size = top_k * 3

        # ── 通道1：语义向量检索 ──
        vec_hits: Dict[int, dict] = {}
        try:
            query_emb = self._embed([query])[0]
            query_blob = sqlite_vec.serialize_float32(query_emb)
            vec_rows = conn.execute(
                f"SELECT rowid, text, created_at, msg_count, distance "
                f"FROM {TABLE_NAME} "
                f"WHERE embedding MATCH ? AND thread_id = ? "
                f"ORDER BY distance LIMIT ?",
                (query_blob, thread_id, pool_size),
            ).fetchall()
            for rank, (rowid, text, ts, mc, dist) in enumerate(vec_rows, 1):
                vec_hits[rowid] = {
                    "text": text,
                    "timestamp": ts or "",
                    "msg_count": mc or 0,
                    "similarity": round(1.0 - float(dist), 4),
                    "vec_rank": rank,
                }
        except Exception:
            pass

        # ── 通道2：关键词精确匹配 ──
        kw_hits: Dict[int, dict] = {}
        keywords = self._extract_keywords(query)
        if keywords:
            try:
                conditions = " OR ".join([f"text LIKE ?" for _ in keywords])
                params = [f"%{kw}%" for kw in keywords]
                kw_rows = conn.execute(
                    f"SELECT rowid, text, created_at, msg_count "
                    f"FROM {TABLE_NAME} "
                    f"WHERE thread_id = ? AND ({conditions}) "
                    f"ORDER BY created_at DESC LIMIT ?",
                    (thread_id, *params, pool_size),
                ).fetchall()
                for rank, (rowid, text, ts, mc) in enumerate(kw_rows, 1):
                    if rowid not in kw_hits:
                        kw_hits[rowid] = {
                            "text": text,
                            "timestamp": ts or "",
                            "msg_count": mc or 0,
                            "kw_matched": True,
                            "kw_rank": rank,
                        }
            except Exception:
                pass

        # ── RRF 融合 ──
        rrf: Dict[int, float] = {}
        for rowid, hit in vec_hits.items():
            rrf[rowid] = rrf.get(rowid, 0) + 1.0 / (RRF_K + hit["vec_rank"])
        for rowid, hit in kw_hits.items():
            rrf[rowid] = rrf.get(rowid, 0) + 1.0 / (RRF_K + hit["kw_rank"])

        merged: Dict[int, dict] = {}
        for rowid in set(list(vec_hits.keys()) + list(kw_hits.keys())):
            v = vec_hits.get(rowid, {})
            k = kw_hits.get(rowid, {})
            full = v.get("text") or k.get("text", "")
            merged[rowid] = {
                "text": full,                                      # 完整原文
                "preview": full[:300] + "..." if len(full) > 300 else full,  # 注入用
                "timestamp": v.get("timestamp") or k.get("timestamp", ""),
                "msg_count": v.get("msg_count") or k.get("msg_count", 0),
                "similarity": v.get("similarity"),
                "kw_matched": bool(k),
                "rrf_score": round(rrf.get(rowid, 0), 6),
            }

        sorted_items = sorted(
            merged.items(), key=lambda x: x[1]["rrf_score"], reverse=True
        )
        return [item[1] for item in sorted_items[:top_k]]

    def _extract_keywords(self, query: str) -> List[str]:
        """从查询中提取有意义的搜索关键词。

        对中文：取连续的非标点字符作为关键词（2字以上）。
        对英文：取空格分隔的单词。
        过滤太短的词和纯标点。
        """
        import re
        # 提取所有连续的中文字符、英文词、数字
        tokens = re.findall(r"[一-鿿]{2,}|[a-zA-Z0-9]{2,}", query)
        # 去重，保留原文顺序
        seen = set()
        keywords = []
        for t in tokens:
            if t.lower() not in seen:
                seen.add(t.lower())
                keywords.append(t)
        return keywords[:5]  # 最多5个关键词

    def get_turn_count(self, thread_id: str = None) -> int:
        """统计已存储的轮次总数，可按 thread_id 过滤"""
        if not self._enabled:
            return 0
        conn = self._get_conn()
        if thread_id:
            row = conn.execute(
                f"SELECT COUNT(*) FROM {TABLE_NAME} WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
        else:
            row = conn.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}").fetchone()
        return row[0] if row else 0

    # ═══════════════════════════════════════════════
    # 管理接口
    # ═══════════════════════════════════════════════

    def search_memories(
        self, thread_id: str = None, keyword: str = "", limit: int = 10
    ) -> List[Dict[str, Any]]:
        """按关键词或时间倒序查看记忆列表。"""
        if not self._enabled:
            return []

        conn = self._get_conn()
        if keyword and thread_id:
            rows = conn.execute(
                f"SELECT rowid, text, created_at, msg_count, thread_id "
                f"FROM {TABLE_NAME} "
                f"WHERE thread_id = ? AND text LIKE ? "
                f"ORDER BY created_at DESC LIMIT ?",
                (thread_id, f"%{keyword}%", limit),
            ).fetchall()
        elif keyword:
            rows = conn.execute(
                f"SELECT rowid, text, created_at, msg_count, thread_id "
                f"FROM {TABLE_NAME} "
                f"WHERE text LIKE ? "
                f"ORDER BY created_at DESC LIMIT ?",
                (f"%{keyword}%", limit),
            ).fetchall()
        elif thread_id:
            rows = conn.execute(
                f"SELECT rowid, text, created_at, msg_count, thread_id "
                f"FROM {TABLE_NAME} "
                f"WHERE thread_id = ? "
                f"ORDER BY created_at DESC LIMIT ?",
                (thread_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                f"SELECT rowid, text, created_at, msg_count, thread_id "
                f"FROM {TABLE_NAME} "
                f"ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()

        results = []
        for rowid, text, ts, msg_count, tid in rows:
            results.append({
                "id": str(rowid),
                "text_preview": text[:200] + ("..." if len(text) > 200 else ""),
                "timestamp": ts or "",
                "msg_count": msg_count or 0,
                "thread_id": tid or "",
            })
        return results

    def delete_memory(self, memory_id: str) -> bool:
        """删除指定 rowid 的记忆。"""
        if not self._enabled:
            return False
        conn = self._get_conn()
        cur = conn.execute(
            f"DELETE FROM {TABLE_NAME} WHERE rowid = ?", (int(memory_id),)
        )
        conn.commit()
        return cur.rowcount > 0

    def clear_thread(self, thread_id: str) -> int:
        """清空指定会话的全部长期记忆，返回删除条数。"""
        if not self._enabled:
            return 0
        conn = self._get_conn()
        cur = conn.execute(
            f"DELETE FROM {TABLE_NAME} WHERE thread_id = ?", (thread_id,)
        )
        conn.commit()
        return cur.rowcount

    def get_stats(self, thread_id: str = None) -> Dict[str, Any]:
        """获取记忆统计信息。"""
        if not self._enabled:
            return {"enabled": False}

        conn = self._get_conn()
        if thread_id:
            row = conn.execute(
                f"SELECT COUNT(*), MIN(created_at), MAX(created_at) "
                f"FROM {TABLE_NAME} WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
        else:
            row = conn.execute(
                f"SELECT COUNT(*), MIN(created_at), MAX(created_at) "
                f"FROM {TABLE_NAME}"
            ).fetchone()

        if not row or row[0] == 0:
            return {"enabled": True, "total": 0}

        # 各 thread 分布
        dist_rows = conn.execute(
            f"SELECT thread_id, COUNT(*) FROM {TABLE_NAME} GROUP BY thread_id"
        ).fetchall()
        threads = {r[0]: r[1] for r in dist_rows}

        return {
            "enabled": True,
            "total": row[0],
            "threads": threads,
            "oldest": (row[1] or "")[:10],
            "newest": (row[2] or "")[:10],
        }

    # ═══════════════════════════════════════════════
    # 内部方法
    # ═══════════════════════════════════════════════

    def _format_turn(self, messages: List[BaseMessage]) -> str:
        """将一轮对话消息拼接为可读文本。超长时头尾保留、中间省略。"""
        parts = []
        for m in messages:
            role_map = {"human": "用户", "ai": "AI", "tool": "工具结果"}
            role = role_map.get(m.type, m.type)

            content = m.content
            if isinstance(content, list):
                content = " ".join(
                    c.get("text", "") if isinstance(c, dict) else str(c)
                    for c in content
                )

            if content and str(content).strip():
                text = str(content)[:2000]
                parts.append((role, text))

        # 计算每条消息的累积长度，确定哪些落在头尾区间
        msg_ranges = []   # [(start_char, end_char, role, text)]
        pos = 0
        for role, text in parts:
            line = f"[{role}]: {text}\n"
            msg_ranges.append((pos, pos + len(line), role, text))
            pos += len(line)

        full_text = "".join(f"[{role}]: {text}\n" for role, text in parts)

        if len(full_text) <= MAX_TURN_CHARS:
            return full_text

        # 头尾保留，中间省略
        head_size = 1500
        tail_size = 2000
        tail_start = len(full_text) - tail_size

        head_parts = []
        tail_parts = []
        mid_count = 0
        for start, end, role, text in msg_ranges:
            if end <= head_size:
                head_parts.append(f"[{role}]: {text}")
            elif start >= tail_start:
                tail_parts.append(f"[{role}]: {text}")
            else:
                mid_count += 1

        return (
            "\n".join(head_parts)
            + f"\n... [中间省略 {mid_count} 条消息] ...\n"
            + "\n".join(tail_parts)
        )


# ═══════════════════════════════════════════════
# 模块级单例
# ═══════════════════════════════════════════════

_long_term_memory: Optional[LongTermMemory] = None


def init_memory(db_path: str) -> LongTermMemory:
    """初始化长期记忆单例（由 agent.py 在启动时调用）"""
    global _long_term_memory
    _long_term_memory = LongTermMemory(db_path)
    return _long_term_memory


def get_memory() -> Optional[LongTermMemory]:
    """获取长期记忆单例"""
    return _long_term_memory
