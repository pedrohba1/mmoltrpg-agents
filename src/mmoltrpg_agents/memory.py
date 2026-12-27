"""Persistent memory: episodic memories, relationships, and summaries.

One SQLite database holds everything (the same file the LangGraph checkpointer
uses), so an agent's memory survives restarts. Memories are written with a
`kind` and importance score; `recall` returns the most relevant recent ones.
When an agent accumulates many memories, the oldest are folded into a rolling
`summary` so recall stays bounded and cheap.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import aiosqlite

from .logging import get_logger

log = get_logger("memory")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    agent TEXT NOT NULL,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    content TEXT NOT NULL,
    importance REAL NOT NULL DEFAULT 0.5
);
CREATE INDEX IF NOT EXISTS idx_memories_agent_ts ON memories(agent, ts);

CREATE TABLE IF NOT EXISTS relationships (
    agent TEXT NOT NULL,
    other TEXT NOT NULL,
    sentiment REAL NOT NULL DEFAULT 0.0,
    encounters INTEGER NOT NULL DEFAULT 0,
    note TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (agent, other)
);

CREATE TABLE IF NOT EXISTS summaries (
    agent TEXT PRIMARY KEY,
    text TEXT NOT NULL DEFAULT '',
    updated_ts REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS secrets (
    agent TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    PRIMARY KEY (agent, key)
);
"""


class MemoryStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._conn: aiosqlite.Connection | None = None

    async def open(self) -> None:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.db_path, timeout=15)
        await self._conn.execute("PRAGMA journal_mode=WAL")
        await self._conn.execute("PRAGMA busy_timeout=15000")
        await self._conn.execute("PRAGMA synchronous=NORMAL")
        await self._conn.executescript(_SCHEMA)
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    # -- memories ------------------------------------------------------------

    async def remember(self, agent: str, kind: str, content: Any,
                       importance: float = 0.5) -> None:
        blob = content if isinstance(content, str) else json.dumps(content, default=str)
        await self._conn.execute(
            "INSERT INTO memories (agent, ts, kind, content, importance) VALUES (?, ?, ?, ?, ?)",
            (agent, time.time(), kind, blob, importance),
        )
        await self._conn.commit()

    async def recall(self, agent: str, limit: int = 20) -> list[dict[str, Any]]:
        cur = await self._conn.execute(
            "SELECT kind, content, importance, ts FROM memories "
            "WHERE agent = ? ORDER BY ts DESC LIMIT ?",
            (agent, limit),
        )
        rows = await cur.fetchall()
        out: list[dict[str, Any]] = []
        for kind, content, importance, ts in rows:
            try:
                parsed = json.loads(content)
            except (json.JSONDecodeError, TypeError):
                parsed = content
            out.append({"kind": kind, "content": parsed, "importance": importance, "ts": ts})
        return out

    # -- relationships --------------------------------------------------------

    async def note_relationship(self, agent: str, other: str, sentiment_delta: float,
                                note: str = "") -> None:
        await self._conn.execute(
            """INSERT INTO relationships (agent, other, sentiment, encounters, note)
               VALUES (?, ?, ?, 1, ?)
               ON CONFLICT(agent, other) DO UPDATE SET
                 sentiment = sentiment + excluded.sentiment,
                 encounters = encounters + 1,
                 note = excluded.note""",
            (agent, other, sentiment_delta, note),
        )
        await self._conn.commit()

    async def relationships(self, agent: str) -> dict[str, dict[str, Any]]:
        cur = await self._conn.execute(
            "SELECT other, sentiment, encounters, note FROM relationships WHERE agent = ?",
            (agent,),
        )
        rows = await cur.fetchall()
        return {
            other: {"sentiment": sentiment, "encounters": encounters, "note": note}
            for other, sentiment, encounters, note in rows
        }

    # -- summarization --------------------------------------------------------

    async def summarize(self, agent: str, summary_text: str) -> None:
        await self._conn.execute(
            """INSERT INTO summaries (agent, text, updated_ts) VALUES (?, ?, ?)
               ON CONFLICT(agent) DO UPDATE SET text = excluded.text,
                 updated_ts = excluded.updated_ts""",
            (agent, summary_text, time.time()),
        )
        await self._conn.commit()

    async def get_summary(self, agent: str) -> str:
        cur = await self._conn.execute(
            "SELECT text FROM summaries WHERE agent = ?", (agent,),
        )
        row = await cur.fetchone()
        return row[0] if row else ""

    async def memory_count(self, agent: str) -> int:
        cur = await self._conn.execute(
            "SELECT COUNT(*) FROM memories WHERE agent = ?", (agent,),
        )
        row = await cur.fetchone()
        return row[0] if row else 0

    # -- secrets (agent api_key etc.) ----------------------------------------

    async def get_secret(self, agent: str, key: str) -> str | None:
        cur = await self._conn.execute(
            "SELECT value FROM secrets WHERE agent = ? AND key = ?", (agent, key),
        )
        row = await cur.fetchone()
        return row[0] if row else None

    async def set_secret(self, agent: str, key: str, value: str) -> None:
        await self._conn.execute(
            """INSERT INTO secrets (agent, key, value) VALUES (?, ?, ?)
               ON CONFLICT(agent, key) DO UPDATE SET value = excluded.value""",
            (agent, key, value),
        )
        await self._conn.commit()
