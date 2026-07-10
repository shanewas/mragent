"""
Storage layer for MRAgent-OSS v0.1.

Three pieces:

* :class:`Storage` — abstract protocol. Anyone writing a backend (Postgres,
  Redis, DuckDB, …) implements these four methods and the factory picks it up.
* :class:`SQLiteStorage` — single-file SQLite, the v0.1 default. Lives at
  ``~/.mragent/store.db`` unless ``MRAGENT_DB_PATH`` is set.
* :class:`MemoryStorage` — in-process dict, for tests and ephemeral
  workflows. Honours A1's concession that a Storage ABC needs ≥2 impls
  to be a real spec.
* :func:`make_storage` — config-driven factory.

Schema (one SQLite file, four tables):

* ``events``      — one row per :class:`EpisodicNode` (status, text, tag, …)
* ``semantics``   — one row per :class:`SemanticNode`
* ``cues``        — one row per :class:`CueNode` (text, tag_list, tag_dict)
* ``links``       — one row per :class:`Link` (cue_id, tag, value_id, kind)
* ``topics``      — one row per :class:`TopicNode`
* ``prune_log``   — audit trail for :py:meth:`Memory.prune`

The full graph wrapper (with all its index dicts) is also stored as a
single JSON blob in the ``graph_state`` table so a fresh process can
warm-start without rebuilding the indexes.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from pydantic import BaseModel, Field

from .graph import MemoryGraph, MemoryStatus


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


class Storage(ABC):
    """Storage protocol — four methods cover all v0.1 use cases."""

    @abstractmethod
    def save_graph(self, graph: MemoryGraph) -> None:
        """Persist the in-memory graph (and any pending mutations)."""

    @abstractmethod
    def load_graph(self) -> MemoryGraph:
        """Rehydrate the graph; returns an empty graph if nothing is stored."""

    @abstractmethod
    def add_event(self, event: Dict[str, Any]) -> None:
        """Persist a single episodic event (post-mutation)."""

    @abstractmethod
    def prune_event(self, event_id: str, reason: str = "") -> None:
        """Mark an event PRUNED; record an audit-trail row."""

    @abstractmethod
    def list_events(
        self, status: Optional[MemoryStatus] = None, limit: int = 1000
    ) -> List[Dict[str, Any]]:
        """List episodic events, optionally filtered by status."""


# ---------------------------------------------------------------------------
# In-memory impl
# ---------------------------------------------------------------------------


class MemoryStorage(Storage):
    """Pure-dict storage. Used by tests and short-lived processes.

    The four required methods just delegate to a :class:`MemoryGraph`
    plus an in-memory prune log.
    """

    def __init__(self) -> None:
        self._graph: MemoryGraph = MemoryGraph()
        self._prune_log: List[Dict[str, Any]] = []

    def save_graph(self, graph: MemoryGraph) -> None:
        # We replace wholesale — same model semantics as a SQLite transaction.
        self._graph = graph

    def load_graph(self) -> MemoryGraph:
        return self._graph

    def add_event(self, event: Dict[str, Any]) -> None:
        # Already in the graph; the Memory class manages the actual write.
        # We accept the call but don't double-write.
        return None

    def prune_event(self, event_id: str, reason: str = "") -> None:
        ev = self._graph.episode_events.get(event_id)
        if ev is None:
            return
        try:
            ev.status = MemoryStatus.PRUNED
        except Exception:
            pass
        self._prune_log.append(
            {"event_id": event_id, "reason": reason, "ts": time.time()}
        )

    def list_events(
        self, status: Optional[MemoryStatus] = None, limit: int = 1000
    ) -> List[Dict[str, Any]]:
        events = list(self._graph.episode_events.values())
        if status is not None:
            target = status.value if hasattr(status, "value") else str(status)
            events = [e for e in events if _status_value(_gv(e, "status", "confirmed")) == target]
        return events[:limit]

    def prune_log(self) -> List[Dict[str, Any]]:
        return list(self._prune_log)


# ---------------------------------------------------------------------------
# SQLite impl
# ---------------------------------------------------------------------------


def _default_db_path() -> str:
    env = os.environ.get("MRAGENT_DB_PATH")
    if env:
        return env
    p = Path.home() / ".mragent" / "store.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    return str(p)


def _gv(obj: Any, key: str, default: Any = None) -> Any:
    """Get a value from either a Pydantic model or a plain dict.

    The graph stores raw model instances (EpisodicNode, CueNode, …) in
    its index dicts, but some code paths also populate it with dicts
    (e.g. after a JSON deserialisation round-trip). This helper makes
    both shapes work transparently so the storage layer doesn't need
    to know which one it got.
    """
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _status_value(s: Any) -> str:
    """Coerce a MemoryStatus enum or its string form to a plain string."""
    if s is None:
        return "confirmed"
    if hasattr(s, "value"):
        return str(s.value)
    return str(s)


SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    time TEXT,
    tag TEXT,
    origin TEXT,
    conversation_time TEXT,
    embedding BLOB,
    status TEXT NOT NULL DEFAULT 'confirmed',
    metadata TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_events_status ON events(status);
CREATE INDEX IF NOT EXISTS ix_events_tag ON events(tag);

CREATE TABLE IF NOT EXISTS semantics (
    event_id TEXT PRIMARY KEY,
    person TEXT NOT NULL,
    text TEXT NOT NULL,
    tag TEXT,
    origin TEXT,
    embedding BLOB,
    status TEXT NOT NULL DEFAULT 'confirmed',
    metadata TEXT,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS cues (
    cue_id TEXT PRIMARY KEY,
    text TEXT NOT NULL UNIQUE,
    tag_list TEXT,
    tag_dict TEXT
);
CREATE INDEX IF NOT EXISTS ix_cues_text ON cues(text);

CREATE TABLE IF NOT EXISTS links (
    link_id TEXT PRIMARY KEY,
    cue_id TEXT NOT NULL,
    tag TEXT NOT NULL,
    value_id TEXT NOT NULL,
    value_kind TEXT NOT NULL DEFAULT 'event',
    weight REAL NOT NULL DEFAULT 1.0,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_links_cue ON links(cue_id);
CREATE INDEX IF NOT EXISTS ix_links_value ON links(value_id);
CREATE INDEX IF NOT EXISTS ix_links_tag ON links(tag);

CREATE TABLE IF NOT EXISTS topics (
    topic_id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    event_list TEXT,
    embedding BLOB,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS prune_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL,
    reason TEXT,
    ts REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS graph_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    payload TEXT NOT NULL,
    updated_at REAL NOT NULL
);
"""


class SQLiteStorage(Storage):
    """Single-file SQLite storage — the v0.1 default.

    Parameters
    ----------
    db_path:
        Path to the SQLite file. ``":memory:"`` is supported for tests.
    """

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path: str = db_path if db_path is not None else _default_db_path()
        self._conn: sqlite3.Connection = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        # Schema is multi-statement; execute one by one.
        for stmt in [s.strip() for s in SCHEMA.split(";") if s.strip()]:
            self._conn.execute(stmt)
        self._conn.commit()

    # ---- public API ----

    def save_graph(self, graph: MemoryGraph) -> None:
        """Replace all per-row tables from the in-memory graph.

        We don't try to compute the diff; the v0.1 in-memory graph is
        cheap to rebuild, and full-table-replace keeps the implementation
        small (one of A1's hard rules).
        """
        cur = self._conn.cursor()
        # Wipe in FK-safe order.
        for tbl in ("links", "events", "semantics", "cues", "topics", "graph_state"):
            cur.execute(f"DELETE FROM {tbl}")
                # Events
        for eid, e in graph.episode_events.items():
            cur.execute(
                "INSERT OR REPLACE INTO events "
                "(event_id, text, time, tag, origin, conversation_time, "
                " embedding, status, metadata, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    eid,
                    _gv(e, "text", ""),
                    _gv(e, "time"),
                    _gv(e, "tag"),
                    _gv(e, "origin"),
                    _gv(e, "conversation_time"),
                    _enc_embedding(_gv(e, "embedding")),
                    _status_value(_gv(e, "status", "confirmed")),
                    json.dumps(_gv(e, "metadata") or {}),
                    float(_gv(e, "created_at", time.time())),
                ),
            )
        # Semantics
        for sid, s in graph.semantic_events.items():
            cur.execute(
                "INSERT OR REPLACE INTO semantics "
                "(event_id, person, text, tag, origin, embedding, status, metadata, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    sid,
                    _gv(s, "person", ""),
                    _gv(s, "text", ""),
                    _gv(s, "tag"),
                    _gv(s, "origin"),
                    _enc_embedding(_gv(s, "embedding")),
                    _status_value(_gv(s, "status", "confirmed")),
                    json.dumps(_gv(s, "metadata") or {}),
                    float(_gv(s, "created_at", time.time())),
                ),
            )
        # Cues
        for ctext, c in graph.keys.items():
            cur.execute(
                "INSERT OR REPLACE INTO cues (cue_id, text, tag_list, tag_dict) "
                "VALUES (?,?,?,?)",
                (
                    _gv(c, "cue_id"),
                    ctext,
                    json.dumps(_gv(c, "tag_list") or []),
                    json.dumps(_gv(c, "tag_dict") or {}),
                ),
            )
        # Links
        for event_id, links in graph.episode_links.items():
            for ld in links:
                cur.execute(
                    "INSERT OR REPLACE INTO links "
                    "(link_id, cue_id, tag, value_id, value_kind, weight, created_at) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (
                        _gv(ld, "link_id"),
                        _gv(ld, "cue_id"),
                        _gv(ld, "tag"),
                        _gv(ld, "value_id"),
                        _gv(ld, "value_kind", "event"),
                        float(_gv(ld, "weight", 1.0)),
                        float(_gv(ld, "created_at", time.time())),
                    ),
                )
        # Topics
        for tid, t in graph.topic_dict.items():
            cur.execute(
                "INSERT OR REPLACE INTO topics (topic_id, text, event_list, embedding, created_at) "
                "VALUES (?,?,?,?,?)",
                (
                    tid,
                    _gv(t, "text", ""),
                    json.dumps(_gv(t, "event_list") or []),
                    _enc_embedding(_gv(t, "embedding")),
                    float(_gv(t, "created_at", time.time())),
                ),
            )
        # Full graph state blob (the index dicts)
        payload = json.dumps(graph.to_dict())
        cur.execute(
            "INSERT OR REPLACE INTO graph_state (id, payload, updated_at) VALUES (1,?,?)",
            (payload, time.time()),
        )
        self._conn.commit()

    def load_graph(self) -> MemoryGraph:
        """Rehydrate the graph.

        Strategy: prefer the ``graph_state`` blob (cheaper, includes all
        index dicts); fall back to per-table reconstruction if absent
        (handy for direct-SQL users).
        """
        cur = self._conn.cursor()
        row = cur.execute("SELECT payload FROM graph_state WHERE id = 1").fetchone()
        if row is not None:
            data = json.loads(row["payload"])
            return MemoryGraph.from_dict(data)

        # Per-table rebuild path.
        graph = MemoryGraph()
        for r in cur.execute("SELECT * FROM events").fetchall():
            d = dict(r)
            d["embedding"] = _dec_embedding(d.get("embedding"))
            d["metadata"] = json.loads(d.get("metadata") or "{}")
            graph.episode_events[d["event_id"]] = d
        for r in cur.execute("SELECT * FROM semantics").fetchall():
            d = dict(r)
            d["embedding"] = _dec_embedding(d.get("embedding"))
            d["metadata"] = json.loads(d.get("metadata") or "{}")
            graph.semantic_events[d["event_id"]] = d
        for r in cur.execute("SELECT * FROM cues").fetchall():
            d = dict(r)
            d["tag_list"] = json.loads(d.get("tag_list") or "[]")
            d["tag_dict"] = json.loads(d.get("tag_dict") or "{}")
            graph.keys[d["text"]] = d
            graph.key_to_values[d["cue_id"]] = []
            graph.by_key[d["cue_id"]] = []
        for r in cur.execute("SELECT * FROM links").fetchall():
            d = dict(r)
            graph.episode_links.setdefault(d["value_id"], []).append(d)
            graph.event_to_keys.setdefault(d["value_id"], []).append(d["cue_id"])
            graph.key_to_values.setdefault(d["cue_id"], []).append(d["value_id"])
            graph.by_key.setdefault(d["cue_id"], []).append(d["value_id"])
            graph.by_tag.setdefault(d["tag"], []).append(d["value_id"])
            if d["tag"] not in graph.tag_list:
                graph.tag_list.append(d["tag"])
        for r in cur.execute("SELECT * FROM topics").fetchall():
            d = dict(r)
            d["event_list"] = json.loads(d.get("event_list") or "[]")
            d["embedding"] = _dec_embedding(d.get("embedding"))
            graph.topic_dict[d["topic_id"]] = d
        return graph

    def add_event(self, event: Any) -> None:
        eid = _gv(event, "event_id")
        if not eid:
            raise ValueError("event must have event_id")
        self._conn.execute(
            "INSERT OR REPLACE INTO events "
            "(event_id, text, time, tag, origin, conversation_time, "
            " embedding, status, metadata, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                eid,
                _gv(event, "text", ""),
                _gv(event, "time"),
                _gv(event, "tag"),
                _gv(event, "origin"),
                _gv(event, "conversation_time"),
                _enc_embedding(_gv(event, "embedding")),
                _status_value(_gv(event, "status", "confirmed")),
                json.dumps(_gv(event, "metadata") or {}),
                float(_gv(event, "created_at", time.time())),
            ),
        )
        self._conn.commit()

    def prune_event(self, event_id: str, reason: str = "") -> None:
        self._conn.execute(
            "UPDATE events SET status = ? WHERE event_id = ?",
            (MemoryStatus.PRUNED.value, event_id),
        )
        self._conn.execute(
            "INSERT INTO prune_log (event_id, reason, ts) VALUES (?,?,?)",
            (event_id, reason, time.time()),
        )
        self._conn.commit()

    def list_events(
        self, status: Optional[MemoryStatus] = None, limit: int = 1000
    ) -> List[Dict[str, Any]]:
        cur = self._conn.cursor()
        if status is None:
            rows = cur.execute(
                "SELECT * FROM events ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        else:
            rows = cur.execute(
                "SELECT * FROM events WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                (status.value, limit),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["embedding"] = _dec_embedding(d.get("embedding"))
            d["metadata"] = json.loads(d.get("metadata") or "{}")
            out.append(d)
        return out

    def prune_log(self, limit: int = 1000) -> List[Dict[str, Any]]:
        cur = self._conn.cursor()
        rows = cur.execute(
            "SELECT * FROM prune_log ORDER BY ts DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        try:
            self._conn.close()
        except sqlite3.ProgrammingError:
            pass


# ---------------------------------------------------------------------------
# Embedding (de)serialization helpers
# ---------------------------------------------------------------------------


def _enc_embedding(emb: Any) -> Optional[bytes]:
    if emb is None:
        return None
    if isinstance(emb, dict) and emb.get("__ndarray__"):
        # Already-tagged ndarray payload from to_dict(); return raw bytes.
        return emb["data"]
    arr = np.asarray(emb, dtype=np.float32).reshape(-1)
    return arr.tobytes()


def _dec_embedding(blob: Optional[bytes]) -> Optional[np.ndarray]:
    if blob is None:
        return None
    return np.frombuffer(blob, dtype=np.float32)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class StorageConfig(BaseModel):
    """Configuration consumed by :func:`make_storage`."""

    backend: str = "sqlite"  # one of: sqlite, memory
    db_path: str = Field(default_factory=_default_db_path)


def make_storage(config: Optional[Union[str, "StorageConfig"]] = None) -> Storage:
    """Return a :class:`Storage` instance based on *config*.

    Accepts either a :class:`StorageConfig` instance **or** a string
    (``db_path``) — when a string is passed, the in-memory backend is
    used if the string equals ``":memory:"`` (or is empty), otherwise
    SQLite at that path.
    """
    if config is None:
        return MemoryStorage()
    if isinstance(config, str):
        if config == ":memory:" or config == "":
            return MemoryStorage()
        return SQLiteStorage(config)
    backend = (config.backend or "sqlite").lower()
    if backend == "sqlite":
        return SQLiteStorage(config.db_path)
    if backend in ("memory", "mem", "dict"):
        return MemoryStorage()
    raise ValueError(f"unknown storage backend: {config.backend!r}")
