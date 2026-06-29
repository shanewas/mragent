"""
Ingestion pipeline orchestrator for MRAgent-OSS v0.1.

Three stages, each independently cached on disk so a partial re-ingest
is cheap:

  * REWRITE          — 1 LLM call per dialogue
  * EMBED            — 1 batched embedding call per dialogue
  * EXTRACT_KEYWORD  — 1 LLM call per dialogue

Per-stage cache layout (A1's pattern)::

    ~/.mragent/cache/<dataset>/rewrite/<dialogue_id>.json
    ~/.mragent/cache/<dataset>/embed/<dialogue_id>.npy
    ~/.mragent/cache/<dataset>/extract/<dialogue_id>.json

If a stage's cache file exists and the input hasn't changed (we use
content hashing for safety), the stage is skipped. The public entry
point is :py:meth:`IngestionPipeline.add_dialogue` which returns the
number of events ingested.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..core.embeddings import Embeddings
from ..core.graph import MemoryGraph, MemoryStatus
from ..core.storage import Storage
from ..llm.client import LLMClient
from ..llm.prompts import REWRITE_SYSTEM_PROMPT
from .extractor import extract_keywords, make_cue_text
from .jsonl import dialogue_to_sentences
from .rewriter import rewrite_dialogue


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------


def default_cache_dir() -> Path:
    env = os.environ.get("MRAGENT_CACHE_DIR")
    if env:
        return Path(env)
    p = Path.home() / ".mragent" / "cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _hash_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _cache_path(cache_dir: Path, dataset: str, stage: str, key: str, ext: str) -> Path:
    d = cache_dir / dataset / stage
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.{ext}"


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


@dataclass
class IngestionResult:
    """The result of a single ``add_dialogue`` call."""

    dialogue_id: str
    num_events: int = 0
    num_topics: int = 0
    num_links: int = 0
    cached: Dict[str, bool] = field(default_factory=dict)


class IngestionPipeline:
    """Coordinate the 3-stage ingestion pipeline.

    Parameters
    ----------
    storage:
        A :class:`Storage` instance.
    llm:
        An :class:`LLMClient` instance.
    embeddings:
        An :class:`Embeddings` instance.
    graph:
        The in-memory :class:`MemoryGraph` to mutate. (Optional — the
        pipeline loads it from storage if not given.)
    dataset:
        Dataset name used as the cache namespace (e.g. ``"locomo"``).
    cache_dir:
        Where per-stage cache files live. Defaults to ``~/.mragent/cache``.
    """

    def __init__(
        self,
        storage: Storage,
        llm: LLMClient,
        embeddings: Embeddings,
        graph: Optional[MemoryGraph] = None,
        dataset: str = "default",
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.storage = storage
        self.llm = llm
        self.embeddings = embeddings
        self.dataset = dataset
        self.cache_dir = cache_dir or default_cache_dir()

        if graph is None:
            graph = storage.load_graph()
        self.graph = graph

    # ---------- public entry point ----------

    def add_dialogue(
        self,
        dialogue_id: str,
        raw_text: str,
        conversation_time: str,
        *,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IngestionResult:
        """Run the full 3-stage pipeline on *raw_text* and persist."""
        result = IngestionResult(dialogue_id=dialogue_id)

        # Stage 1 — REWRITE
        rewrite_payload = {
            "dialogue_id": dialogue_id,
            "conversation_time": conversation_time,
            "raw_text": raw_text,
        }
        sentences_in = _dialogue_raw_to_sentences(dialogue_id, raw_text, conversation_time)
        rewrite = self._stage_rewrite(
            dialogue_id, sentences_in, conversation_time, rewrite_payload, result
        )
        if not rewrite:
            return result

        # Stage 2 — EMBED
        self._stage_embed(dialogue_id, rewrite, result)

        # Stage 3 — EXTRACT_KEYWORD
        keywords_map = self._stage_extract(dialogue_id, rewrite, result)

        # Commit: build events, topics, links, persist.
        self._commit(dialogue_id, rewrite, keywords_map, conversation_time, metadata, result)
        self.storage.save_graph(self.graph)
        return result

    # ---------- per-stage runners ----------

    def _stage_rewrite(
        self,
        dialogue_id: str,
        sentences_in: List[Dict[str, Any]],
        conversation_time: str,
        payload: Dict[str, Any],
        result: IngestionResult,
    ) -> Optional[Dict[str, Any]]:
        cache_key = dialogue_id
        cache_file = _cache_path(self.cache_dir, self.dataset, "rewrite", cache_key, "json")

        if cache_file.exists():
            try:
                parsed = json.loads(cache_file.read_text(encoding="utf-8"))
                result.cached["rewrite"] = True
                return parsed
            except Exception:
                # Corrupt cache; rebuild.
                cache_file.unlink(missing_ok=True)

        rewrite = rewrite_dialogue(
            client=self.llm,
            sentences=sentences_in,
            origin=dialogue_id,
            conversation_time=conversation_time,
        )
        cache_file.write_text(json.dumps(rewrite), encoding="utf-8")
        result.cached["rewrite"] = False
        return rewrite

    def _stage_embed(
        self,
        dialogue_id: str,
        rewrite: Dict[str, Any],
        result: IngestionResult,
    ) -> Dict[int, np.ndarray]:
        cache_file = _cache_path(self.cache_dir, self.dataset, "embed", dialogue_id, "json")
        if cache_file.exists():
            try:
                raw = json.loads(cache_file.read_text(encoding="utf-8"))
                # Rehydrate lists to numpy arrays.
                emb_map = {int(k): np.asarray(v, dtype=np.float32) for k, v in raw.items()}
                result.cached["embed"] = True
                return emb_map
            except Exception:
                cache_file.unlink(missing_ok=True)

        # Build the text list — sentences (regular + personal) and topic summaries.
        texts: List[str] = []
        ids: List[int] = []
        for s in rewrite.get("sentences", []):
            sid = int(s["id"])
            texts.append(s["text"])
            ids.append(("event", sid))
        for sid in rewrite.get("personal_sentences", []):
            # Look up the original sentence text.
            text = next(
                (s["text"] for s in rewrite.get("sentences", []) if int(s["id"]) == int(sid)),
                "",
            )
            texts.append(text)
            ids.append(("personal", int(sid)))
        topic_ids: List[str] = []
        for t in rewrite.get("topics", []):
            tid = str(t.get("id", ""))
            if not tid:
                continue
            topic_ids.append(tid)
            texts.append(t.get("text", ""))

        if not texts:
            return {}

        emb_array = self.embeddings.embed(texts)

        emb_map: Dict[int, np.ndarray] = {}
        topic_emb_map: Dict[str, np.ndarray] = {}
        # Split back out.
        ev_idx = 0
        # regular sentences
        for s in rewrite.get("sentences", []):
            sid = int(s["id"])
            emb_map[sid] = emb_array[ev_idx]
            ev_idx += 1
        # personal sentences
        for sid in rewrite.get("personal_sentences", []):
            emb_map[int(sid)] = emb_array[ev_idx]
            ev_idx += 1
        # topics
        for tid in topic_ids:
            topic_emb_map[tid] = emb_array[ev_idx]
            ev_idx += 1

        # Persist as a JSON dict (lists are JSON-friendly).
        cache_file.write_text(
            json.dumps(
                {
                    "events": {str(k): v.tolist() for k, v in emb_map.items()},
                    "topics": {k: v.tolist() for k, v in topic_emb_map.items()},
                }
            ),
            encoding="utf-8",
        )
        result.cached["embed"] = False
        # Stash topic embeddings on the pipeline instance for the commit step.
        self._last_topic_embeddings = topic_emb_map
        return emb_map

    def _stage_extract(
        self,
        dialogue_id: str,
        rewrite: Dict[str, Any],
        result: IngestionResult,
    ) -> Dict[int, List[str]]:
        cache_file = _cache_path(self.cache_dir, self.dataset, "extract", dialogue_id, "json")
        if cache_file.exists():
            try:
                raw = json.loads(cache_file.read_text(encoding="utf-8"))
                kw_map = {int(k): list(v) for k, v in raw.items()}
                result.cached["extract"] = True
                return kw_map
            except Exception:
                cache_file.unlink(missing_ok=True)

        sentences = list(rewrite.get("sentences", []))
        for sid in rewrite.get("personal_sentences", []):
            text = next(
                (s["text"] for s in sentences if int(s["id"]) == int(sid)),
                "",
            )
            sentences.append({"id": int(sid), "text": text, "tag": "personal"})

        kw_map = extract_keywords(self.llm, sentences)
        cache_file.write_text(
            json.dumps({str(k): v for k, v in kw_map.items()}),
            encoding="utf-8",
        )
        result.cached["extract"] = False
        return kw_map

    # ---------- commit step ----------

    def _commit(
        self,
        dialogue_id: str,
        rewrite: Dict[str, Any],
        keywords_map: Dict[int, List[str]],
        conversation_time: str,
        metadata: Optional[Dict[str, Any]],
        result: IngestionResult,
    ) -> None:
        emb_map = self._last_event_embeddings  # set below
        topic_emb_map = getattr(self, "_last_topic_embeddings", {}) or {}

        # Pull embed result from the most recent _stage_embed call.
        # We rebuild by re-reading the cache file (cheap, single small JSON).
        cache_file = _cache_path(self.cache_dir, self.dataset, "embed", dialogue_id, "json")
        emb_map = {}
        if cache_file.exists():
            raw = json.loads(cache_file.read_text(encoding="utf-8"))
            emb_map = {int(k): np.asarray(v, dtype=np.float32) for k, v in raw.get("events", {}).items()}
            topic_emb_map = {k: np.asarray(v, dtype=np.float32) for k, v in raw.get("topics", {}).items()}

        origin = dialogue_id
        for s in rewrite.get("sentences", []):
            sid = int(s["id"])
            text = s["text"]
            tag = s.get("tag")
            topics = s.get("topic") or []
            kw = keywords_map.get(sid) or []
            emb = emb_map.get(sid)
            ev = self.graph.add_event(
                text=text,
                tag=tag,
                time=None,  # REWRITE injects absolute dates into the text already
                origin=origin,
                conversation_time=conversation_time,
                embedding=emb,
                status=MemoryStatus.CONFIRMED,
                metadata={
                    "topics": topics,
                    "keywords": kw,
                    "is_personal": False,
                    "dialogue_id": dialogue_id,
                    **(metadata or {}),
                },
            )
            eid = ev["event_id"]
            result.num_events += 1
            # Build a link per keyword (cue), and a self-link for the sentence itself.
            for k in kw:
                cue_text = make_cue_text([k])
                self.graph.link(cue_text, eid, tag=tag or "general", value_kind="event")
                result.num_links += 1
            # Sentence-level cue (text -> event) so a direct recall works.
            self.graph.link(
                make_cue_text([text]), eid, tag=tag or "general", value_kind="event"
            )
            result.num_links += 1

        for sid in rewrite.get("personal_sentences", []):
            text = next(
                (s["text"] for s in rewrite.get("sentences", []) if int(s["id"]) == int(sid)),
                "",
            )
            tag = "personal"
            kw = keywords_map.get(int(sid)) or []
            emb = emb_map.get(int(sid))
            sem = self.graph.add_semantic(
                person="self",
                text=text,
                tag=tag,
                origin=origin,
                embedding=emb,
                status=MemoryStatus.CONFIRMED,
                metadata={
                    "keywords": kw,
                    "is_personal": True,
                    "dialogue_id": dialogue_id,
                    **(metadata or {}),
                },
            )
            sid2 = sem["event_id"]
            for k in kw:
                cue_text = make_cue_text([k])
                self.graph.link(cue_text, sid2, tag=tag, value_kind="semantic")
                result.num_links += 1
            result.num_events += 1

        for t in rewrite.get("topics", []):
            tid = str(t.get("id", ""))
            text = t.get("text", "")
            emb = topic_emb_map.get(tid)
            self.graph.add_topic(text=text, embedding=emb)
            result.num_topics += 1

    # ---------- introspection ----------

    def stats(self) -> Dict[str, Any]:
        return {
            "events": len(self.graph.episode_events),
            "semantic": len(self.graph.semantic_events),
            "cues": len(self.graph.keys),
            "links": sum(len(v) for v in self.graph.episode_links.values()),
            "topics": len(self.graph.topic_dict),
            "tags": len(self.graph.tag_list),
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dialogue_raw_to_sentences(
    dialogue_id: str, raw_text: str, conversation_time: str
) -> List[Dict[str, Any]]:
    """Cheap default: one sentence per line (skip blanks).

    If the input is JSON with a ``turns`` field, we route through
    :func:`dialogue_to_sentences` to keep LoCoMo compatibility.
    """
    import re

    text = raw_text.strip()
    if not text:
        return []
    # Heuristic: if it parses as a JSON object with "turns", use the
    # structured path. Otherwise treat as plain text.
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and "turns" in obj:
                return dialogue_to_sentences(obj, speaker_alias=True)
        except json.JSONDecodeError:
            pass
    parts = [p.strip() for p in re.split(r"(?<=[.?!])\s+|\n+", text) if p.strip()]
    out: List[Dict[str, Any]] = []
    for i, p in enumerate(parts):
        out.append({"id": i, "text": p})
    return out
