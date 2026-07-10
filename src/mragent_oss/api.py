"""
Public Python API for MRAgent-OSS v0.1.

The :class:`Memory` class is the single entry point. Six verbs cover the
full reasoning-aware memory lifecycle (per SPEC.md §2.4 + POSITION-A1 §7.2):

  * :py:meth:`Memory.retain`     — add a confirmed memory
  * :py:meth:`Memory.recall`     — vector + keyword recall over the graph
  * :py:meth:`Memory.reflect`    — LLM-synthesised answer from recalled memories
  * :py:meth:`Memory.tentative`  — add a TENTATIVE memory (reasoning scratch)
  * :py:meth:`Memory.prune`      — mark a memory PRUNED (with audit trail)
  * :py:meth:`Memory.promote`    — TENTATIVE -> CONFIRMED
  * :py:meth:`Memory.link`       — explicit memory-to-memory link

Plus :py:meth:`Memory.ingest` for batch JSONL ingestion.

The class is intentionally framework-agnostic: no MCP, no CLI, no
adapters. Track B wires those on top.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from pydantic import BaseModel, Field

from .core.embeddings import (
    DeterministicEmbeddings,
    Embeddings,
    OpenAIEmbeddings,
    make_embeddings,
)
from .core.graph import MemoryGraph, MemoryStatus
from .core.storage import (
    MemoryStorage,
    SQLiteStorage,
    Storage,
    StorageConfig,
    make_storage,
)
from .ingest.jsonl import iter_jsonl
from .ingest.pipeline import IngestionPipeline
from .llm.client import LLMClient, TokenCounter
from .llm.prompts import ANSWER_SORT_PROMPT


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def _default_db_path() -> str:
    env = os.environ.get("MRAGENT_DB_PATH")
    if env:
        return env
    p = Path.home() / ".mragent" / "store.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    return str(p)


class MemoryConfig(BaseModel):
    """Public configuration for :class:`Memory`.

    All fields are optional and have env-var fallbacks so a caller
    can simply do ``Memory()`` in a properly-configured shell.
    """

    db_path: str = Field(default_factory=_default_db_path)
    storage_backend: str = "sqlite"            # "sqlite" or "memory"
    embeddings_backend: str = "openai"         # "openai", "local", "deterministic"
    embeddings_model: str = "text-embedding-3-small"
    embeddings_dim: Optional[int] = None       # override model-native dim
    llm_model: str = "gpt-4o-mini"
    llm_base_url: Optional[str] = None
    llm_api_key: Optional[str] = None
    llm_api_key_env: str = "OPENAI_API_KEY"    # the env var to read on init
    dataset: str = "default"                   # cache namespace
    max_rounds: int = 8                        # for retrieval loop (Track B)
    max_tool_calls: int = 50                   # for retrieval loop (Track B)
    recall_default_scope: str = "confirmed"    # default scope for recall()
    recall_default_k: int = 10

    @classmethod
    def from_env(cls) -> "MemoryConfig":
        """Build a config from environment variables."""
        return cls(
            db_path=os.environ.get("MRAGENT_DB_PATH", _default_db_path()),
            llm_model=os.environ.get("MRAGENT_LLM_MODEL", "gpt-4o-mini"),
            llm_base_url=os.environ.get("OPENAI_BASE_URL") or os.environ.get("MRAGENT_LLM_BASE_URL"),
            llm_api_key=os.environ.get(os.environ.get("MRAGENT_LLM_API_KEY_ENV", "OPENAI_API_KEY")),
            embeddings_model=os.environ.get("MRAGENT_EMBEDDINGS_MODEL", "text-embedding-3-small"),
        )


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class MemoryHit:
    """A single recalled memory."""

    memory_id: str
    text: str
    score: float
    status: str
    tag: Optional[str] = None
    metadata: Dict[str, Any] = None  # type: ignore[assignment]
    kind: str = "event"             # "event" | "semantic" | "topic"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "text": self.text,
            "score": self.score,
            "status": self.status,
            "tag": self.tag,
            "metadata": dict(self.metadata or {}),
            "kind": self.kind,
        }


# ---------------------------------------------------------------------------
# Memory class
# ---------------------------------------------------------------------------


class Memory:
    """The public MRAgent-OSS v0.1 entry point.

    Usage::

        from mragent import Memory, MemoryConfig

        m = Memory(MemoryConfig(db_path=":memory:", llm_api_key="dummy"))
        mid = m.retain("Nate won a goldfish at the fair.", kind="fact")
        hits = m.recall("What did Nate win?", k=5)
        for h in hits:
            print(h.memory_id, h.text, h.score)
    """

    def __init__(self, config: Optional[MemoryConfig] = None) -> None:
        self.config = config or MemoryConfig.from_env()

        # Storage
        if self.config.storage_backend == "memory":
            self.storage: Storage = MemoryStorage()
        else:
            self.storage = SQLiteStorage(self.config.db_path)
        self.graph: MemoryGraph = self.storage.load_graph()

        # Embeddings
        self.embeddings: Embeddings = self._build_embeddings(self.config)

        # LLM
        api_key = self.config.llm_api_key or os.environ.get(self.config.llm_api_key_env)
        self.token_counter = TokenCounter()
        self.llm = LLMClient(
            model=self.config.llm_model,
            api_key=api_key,
            base_url=self.config.llm_base_url,
            token_counter=self.token_counter,
        )

        # Ingestion pipeline (lazy — built on first ingest call)
        self._pipeline: Optional[IngestionPipeline] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Persist the graph and close any open resources."""
        try:
            self.storage.save_graph(self.graph)
        finally:
            if isinstance(self.storage, SQLiteStorage):
                self.storage.close()

    def __enter__(self) -> "Memory":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # 6 verbs
    # ------------------------------------------------------------------

    def retain(
        self,
        content: str,
        kind: str = "fact",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Add *content* to the graph as a CONFIRMED memory.

        Parameters
        ----------
        content:
            The fact or statement to remember.
        kind:
            Logical kind — currently informational only. v0.1 stores it
            in ``metadata["kind"]``. Future versions may use it to
            dispatch to different node types.
        metadata:
            Free-form dict merged into the event's metadata.

        Returns
        -------
        The new memory id (event_id).
        """
        emb = self._embed_one(content)
        ev = self.graph.add_event(
            text=content,
            tag=(metadata or {}).get("tag"),
            embedding=emb,
            status=MemoryStatus.CONFIRMED,
            metadata={**(metadata or {}), "kind": kind},
        )
        eid = ev.event_id
        for tok in _tokens(content):
            if len(tok) > 2:
                self.graph.link(tok, eid, tag=(metadata or {}).get("tag") or "general", value_kind="event")
        self.storage.save_graph(self.graph)
        return eid

    def recall(
        self,
        query: str,
        k: Optional[int] = None,
        scope: Optional[str] = None,
    ) -> List[MemoryHit]:
        """Recall memories relevant to *query*.

        Combines naive cue-text search with a cosine-similarity rerank
        over the embeddings of candidate events. Returns up to *k* hits
        sorted by descending score.

        Parameters
        ----------
        query:
            The question or phrase to recall against.
        k:
            Number of hits to return. Defaults to
            :py:attr:`MemoryConfig.recall_default_k`.
        scope:
            One of ``"confirmed"`` (default), ``"tentative"``, ``"all"``,
            or ``"pruned"``. Filters the candidate set by status.

        Notes
        -----
        This method does **not** run the LLM-driven retrieval loop with
        active reconstruction — that lives in Track B. ``recall`` here
        is the deterministic, embedding-only path that the LLM loop can
        use as a building block.
        """
        k = k or self.config.recall_default_k
        scope = scope or self.config.recall_default_scope
        candidates = self._candidate_events(scope)
        if not candidates:
            return []

        # Score: cosine similarity + token-overlap boost.
        q_emb = self._embed_one(query)
        scored: List[MemoryHit] = []
        q_tokens = set(_tokens(query))
        for ev in candidates:
            emb_obj = getattr(ev, "embedding", None)
            if emb_obj is None and isinstance(ev, dict):
                emb_obj = ev.get("embedding")
            # Rehydrate ndarray-tagged dicts from the SQLite round-trip.
            if isinstance(emb_obj, dict) and emb_obj.get("__ndarray__"):
                import base64
                shape = tuple(emb_obj["shape"])
                raw = base64.b64decode(emb_obj["data_b64"]) if "data_b64" in emb_obj else emb_obj["data"]
                emb_obj = np.frombuffer(raw, dtype=np.float32).reshape(shape)
            sim = 0.0
            if emb_obj is not None and q_emb is not None:
                arr = np.asarray(emb_obj, dtype=np.float32)
                q = np.asarray(q_emb, dtype=np.float32)
                denom = float(np.linalg.norm(arr) * np.linalg.norm(q))
                if denom > 1e-12:
                    sim = float(np.dot(arr, q) / denom)
            ev_text = getattr(ev, "text", None)
            if ev_text is None and isinstance(ev, dict):
                ev_text = ev.get("text", "")
            ev_status = getattr(ev, "status", None)
            if ev_status is None and isinstance(ev, dict):
                ev_status = ev.get("status", "confirmed")
            ev_tag = getattr(ev, "tag", None)
            if ev_tag is None and isinstance(ev, dict):
                ev_tag = ev.get("tag")
            ev_meta = getattr(ev, "metadata", None)
            if ev_meta is None and isinstance(ev, dict):
                ev_meta = ev.get("metadata") or {}
            ev_id = getattr(ev, "event_id", None)
            if ev_id is None and isinstance(ev, dict):
                ev_id = ev.get("event_id")
            ev_tokens = set(_tokens(ev_text or ""))
            overlap = len(q_tokens & ev_tokens) * 0.05
            score = sim + overlap
            if score > 0:
                scored.append(
                    MemoryHit(
                        memory_id=ev_id,
                        text=ev_text or "",
                        score=score,
                        status=(ev_status.value if hasattr(ev_status, "value") else str(ev_status)),
                        tag=ev_tag,
                        metadata=ev_meta,
                        kind="event",
                    )
                )
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:k]

    def reflect(self, query: str, k: Optional[int] = None) -> str:
        """Recall memories and synthesize an answer with the LLM.

        Uses :py:data:`mragent_oss.llm.prompts.ANSWER_SORT_PROMPT`. Returns
        the answer text or ``"I don't know"`` if the recall is empty.
        """
        k = k or self.config.recall_default_k
        hits = self.recall(query, k=k)
        if not hits:
            return "I don't know."
        evidence = [
            {"id": h.memory_id, "text": h.text, "tag": h.tag or "general"}
            for h in hits
        ]
        payload = (
            "Question: " + query + "\n\n"
            "Evidence (JSON):\n" + _json_dumps(evidence)
        )
        resp = self.llm.chat(
            messages=[
                {"role": "system", "content": ANSWER_SORT_PROMPT},
                {"role": "user", "content": payload},
            ],
            temperature=0.0,
        )
        return resp.content.strip() or "I don't know."

    def tentative(
        self,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Add *content* as a TENTATIVE memory (reasoning-branch scratch).

        Tentative memories are excluded from :py:meth:`recall` by default
        but can be promoted to CONFIRMED via :py:meth:`promote`.
        """
        emb = self._embed_one(content)
        ev = self.graph.add_event(
            text=content,
            tag=(metadata or {}).get("tag"),
            embedding=emb,
            status=MemoryStatus.TENTATIVE,
            metadata={**(metadata or {}), "kind": "tentative"},
        )
        eid = ev.event_id
        for tok in _tokens(content):
            if len(tok) > 2:
                self.graph.link(tok, eid, tag="tentative", value_kind="event")
        self.storage.save_graph(self.graph)
        return eid

    def prune(self, memory_id: str, reason: str = "") -> None:
        """Mark *memory_id* as PRUNED. Records an audit-trail row."""
        ev = self.graph.episode_events.get(memory_id)
        if ev is None:
            sem = self.graph.semantic_events.get(memory_id)
            if sem is not None:
                sem.status = MemoryStatus.PRUNED
                self.storage.save_graph(self.graph)
            return
        ev.status = MemoryStatus.PRUNED
        self.storage.prune_event(memory_id, reason=reason)
        # We do NOT remove the event from the in-memory graph — pruning
        # is a soft delete; the event stays in `episode_events` for audit.
        self.storage.save_graph(self.graph)

    def promote(self, memory_id: str) -> None:
        """Promote a TENTATIVE memory to CONFIRMED."""
        ev = self.graph.episode_events.get(memory_id)
        if ev is None:
            sem = self.graph.semantic_events.get(memory_id)
            if sem is not None:
                sem.status = MemoryStatus.CONFIRMED
                self.storage.save_graph(self.graph)
            return
        cur = ev.status.value if hasattr(ev.status, "value") else str(ev.status)
        if cur == MemoryStatus.TENTATIVE.value:
            ev.status = MemoryStatus.CONFIRMED
            self.storage.add_event(ev)
            self.storage.save_graph(self.graph)

    def link(
        self,
        a: str,
        b: str,
        kind: str = "supports",
    ) -> str:
        """Create an explicit link between two memory ids.

        The link is stored as a synthetic cue ("memory:<a>") linked to
        ``b`` with the given ``kind`` as tag. This is a thin shim over
        :py:meth:`MemoryGraph.link`; Track B's MCP server exposes
        richer link types if needed.
        """
        return self.graph.link(
            cue_text=f"memory:{a}",
            value_id=b,
            tag=kind,
            value_kind="event",
        )

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest(self, path: str) -> Dict[str, int]:
        """Batch-ingest a JSONL file (LoCoMo format compatible)."""
        if self._pipeline is None:
            self._pipeline = IngestionPipeline(
                storage=self.storage,
                llm=self.llm,
                embeddings=self.embeddings,
                graph=self.graph,
                dataset=self.config.dataset,
            )
        total_events = 0
        total_topics = 0
        total_links = 0
        for dialogue in iter_jsonl(path):
            did = str(dialogue.get("dialogue_id") or dialogue.get("id") or "unknown")
            ctime = str(
                dialogue.get("conversation_time")
                or dialogue.get("time")
                or "1970-01-01T00:00:00"
            )
            # Build raw text from turns if needed.
            if "raw_text" in dialogue:
                raw_text = str(dialogue["raw_text"])
            else:
                turns = dialogue.get("turns") or []
                lines = []
                for t in turns:
                    if not isinstance(t, dict):
                        continue
                    sp = t.get("speaker", "speaker")
                    txt = t.get("text", "")
                    lines.append(f"{sp}: {txt}")
                raw_text = "\n".join(lines) or did
            res = self._pipeline.add_dialogue(
                dialogue_id=did, raw_text=raw_text, conversation_time=ctime
            )
            total_events += res.num_events
            total_topics += res.num_topics
            total_links += res.num_links
        # Pipeline mutated the graph in place — persist.
        self.storage.save_graph(self.graph)
        return {
            "events": total_events,
            "topics": total_topics,
            "links": total_links,
            "dialogues": sum(1 for _ in iter_jsonl(path)),
        }

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        return {
            "events": len(self.graph.episode_events),
            "semantic": len(self.graph.semantic_events),
            "cues": len(self.graph.keys),
            "topics": len(self.graph.topic_dict),
            "tags": len(self.graph.tag_list),
            "persons": len(self.graph.persona_list),
            "tokens": self.token_counter.to_dict(),
        }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_embeddings(self, cfg: MemoryConfig) -> Embeddings:
        if cfg.embeddings_backend == "deterministic":
            return DeterministicEmbeddings(dim=cfg.embeddings_dim or 64)
        if cfg.embeddings_backend == "local":
            from .core.embeddings import LocalEmbeddings
            return LocalEmbeddings(model=cfg.embeddings_model)
        # default: openai-compatible
        kwargs: Dict[str, Any] = {
            "model": cfg.embeddings_model,
            "base_url": cfg.llm_base_url,
        }
        if cfg.llm_api_key:
            kwargs["api_key"] = cfg.llm_api_key
        if cfg.embeddings_dim is not None:
            kwargs["dimensions"] = cfg.embeddings_dim
        return OpenAIEmbeddings(**kwargs)

    def _embed_one(self, text: str) -> Optional[np.ndarray]:
        if not text.strip():
            return None
        try:
            arr = self.embeddings.embed([text])
        except Exception:
            # Embedding failures (e.g. no API key) shouldn't kill retain().
            return None
        if arr.shape[0] == 0:
            return None
        return arr[0]

    def _candidate_events(self, scope: str) -> List[Dict[str, Any]]:
        s = (scope or "confirmed").lower()
        if s == "all":
            return self.graph.all_events()
        if s == "tentative":
            return self.graph.all_events(MemoryStatus.TENTATIVE)
        if s == "pruned":
            return self.graph.all_events(MemoryStatus.PRUNED)
        if s == "confirmed":
            return self.graph.all_events(MemoryStatus.CONFIRMED)
        # Unknown scope: default to confirmed.
        return self.graph.all_events(MemoryStatus.CONFIRMED)


# ---------------------------------------------------------------------------
# Token / sentence helpers
# ---------------------------------------------------------------------------


def _tokens(text: str) -> List[str]:
    """Cheap word tokenizer. Lowercases, strips punctuation, drops < 1 char."""
    import re
    return [t for t in re.findall(r"[A-Za-z0-9_]+", text.lower()) if t]


def _json_dumps(obj: Any) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False, indent=2)
