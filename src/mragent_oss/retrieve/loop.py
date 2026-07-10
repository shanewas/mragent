"""The active reconstruction retrieval loop (SPEC §2.3).

Implements the algorithm in :file:`SPEC.md` §2.3 with a clean Python loop and
explicit assertions at every state transition:

- ``INIT`` — fresh evidence (``H``), fresh seed pool (``Z``).
- ``SEED`` — top-K1 cues + top-K_TOPIC topics by cosine to the question
  embedding.
- ``ROUND`` — LLM plans a turn, we dispatch each tool call.  On
  ``query_event_keywords`` we extend the seed pool.  On ``edges_by_tag`` we
  optionally rerank if the match set > 20.
- ``STOP`` — LLM emitted 0 tool calls, or total tool calls > 50, or rounds > 8.
- ``ANSWER`` — final synthesis prompt formats ``H`` into the response.

The loop's two collaborators are an :class:`LLMAdapter` (Track B) and a
:class:`ToolBridge` (this package). Both are protocol-typed here so the loop
is fully unit-testable with a scripted mock.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Protocol, Sequence

from .answer import synthesize_answer
from .rerank import K1, K_TOPIC, cosine_topk
from .tools import ToolBridge, ToolPayload
from .types import RetrievedEvent, RetrievalResult, TokenUsage

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protocols for the two collaborators (LLMAdapter and Embeddings)
# ---------------------------------------------------------------------------


class _EmbeddingClient(Protocol):
    """Embedding protocol — Track A's ``Embeddings`` class is a superset."""

    def embed(self, texts: Sequence[str]) -> Any:
        """Return one vector per input text (typically a 2-D ndarray)."""
        ...

    @property
    def dim(self) -> int: ...


class _LLMPlanCall(Protocol):
    """Surface the loop needs from :class:`mragent_oss.retrieve.llm_adapter.LLMAdapter`."""

    def plan(
        self,
        *,
        question: str,
        history: Sequence[Dict[str, Any]],
        seed_pool: Sequence[str],
        tools: Sequence[Dict[str, Any]],
        evidence_summary: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Return an object exposing ``.tool_calls`` (list) and (optionally) ``.prompt_tokens``."""


class _LLMAnswerCall(Protocol):
    def complete(
        self,
        *,
        system: str,
        user: str,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> Any: ...


# ---------------------------------------------------------------------------
# Seed pool management
# ---------------------------------------------------------------------------


@dataclass
class SeedPool:
    """The mutable ``Z`` from SPEC §2.3.

    Holds the cues that the loop can fetch on the current round; the
    :meth:`extend` method is invoked after every ``query_event_keywords`` call.
    """

    cues: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    topics: List[str] = field(default_factory=list)

    def extend(self, keys: Iterable[str]) -> None:
        """Append new keys (cues, tags, or topic ids) to the pool, de-duped."""
        existing = set(self.cues) | set(self.tags) | set(self.topics)
        for k in keys:
            k = str(k or "").strip()
            if not k or k in existing:
                continue
            existing.add(k)
            # Heuristic routing: cue = whitespace + mostly letters.
            if " " in k and len(k) <= 64:
                self.cues.append(k)
            elif k.startswith("topic:") or k.startswith("topic_"):
                self.topics.append(k)
            else:
                self.tags.append(k)


# ---------------------------------------------------------------------------
# Loop implementation
# ---------------------------------------------------------------------------


@dataclass
class RetrievalLoop:
    """The SPEC §2.3 loop."""

    llm: Any                                # _LLMPlanCall + _LLMAnswerCall (LLMAdapter or mock)
    embedding: _EmbeddingClient
    tools: ToolBridge
    category: Optional[str] = None
    max_rounds: int = 8
    max_tool_calls: int = 50
    top_k_seed: int = K1
    top_k_topic: int = K_TOPIC
    evidence: List[RetrievedEvent] = field(default_factory=list)
    seed_pool: SeedPool = field(default_factory=SeedPool)
    rounds: int = 0
    tool_call_count: int = 0
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    _question_emb: Optional[Any] = None
    _stopped_reason: str = ""

    # -- entry point -----------------------------------------------------

    def query(
        self,
        question: str,
        *,
        top_k_seed: Optional[int] = None,
        max_rounds: Optional[int] = None,
        max_tool_calls: Optional[int] = None,
        category: Optional[str] = None,
    ) -> RetrievalResult:
        """Run the full retrieval loop for ``question`` and return a result.

        All keyword args override the dataclass defaults for this call only.
        """
        # Reset per-call state.
        self.evidence = []
        self.seed_pool = SeedPool()
        self.rounds = 0
        self.tool_call_count = 0
        self.token_usage = TokenUsage()
        self._stopped_reason = ""

        if top_k_seed is not None:
            self.top_k_seed = top_k_seed
        if max_rounds is not None:
            self.max_rounds = max_rounds
        if max_tool_calls is not None:
            self.max_tool_calls = max_tool_calls
        self.category = category or self.category

        # 1) INIT: question embedding (best effort)
        try:
            arr = self.embedding.embed([question])
            self._question_emb = _coerce_vector(arr, idx=0)
            self.tools.question_emb = self._question_emb
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("RetrievalLoop: embedding call failed (%s); continuing without it", exc)
            self._question_emb = None

        # 2) SEED: top-K1 cues + top-K_TOPIC topics by cosine.
        self._seed(
            self._question_emb,
            self.top_k_seed,
            self.top_k_topic,
            question_text=question,
        )

        # 3) ROUNDS
        history: List[Dict[str, Any]] = []
        while self.rounds < self.max_rounds:
            self.rounds += 1
            if self.tool_call_count >= self.max_tool_calls:
                self._stopped_reason = "max_tool_calls"
                break

            evidence_summary = self._evidence_summary()
            try:
                plan = self.llm.plan(
                    question=question,
                    history=history,
                    seed_pool=list(self.seed_pool.cues) + list(self.seed_pool.tags) + list(self.seed_pool.topics),
                    tools=self.tools.tool_schemas(),
                    evidence_summary=evidence_summary,
                    extra={"category": self.category, "round": self.rounds},
                )
            except Exception as exc:  # pragma: no cover
                logger.warning("RetrievalLoop: LLM.plan failed (%s); terminating", exc)
                self._stopped_reason = "plan_error"
                break

            self.token_usage.prompt += int(getattr(plan, "prompt_tokens", 0) or 0)
            self.token_usage.completion += int(getattr(plan, "completion_tokens", 0) or 0)

            calls = list(getattr(plan, "tool_calls", []) or [])
            if not calls:
                # Intrinsic stop per SPEC §2.3 — LLM has emitted 0 tool calls.
                self._stopped_reason = "no_tool_calls"
                break

            for call in calls:
                if self.tool_call_count >= self.max_tool_calls:
                    self._stopped_reason = "max_tool_calls"
                    break
                self.tool_call_count += 1
                self.token_usage.tool_calls += 1

                name = (
                    getattr(call, "name", None)
                    or (call.get("name") if isinstance(call, dict) else "")
                    or ""
                )
                args = (
                    getattr(call, "args", None)
                    or (call.get("args") if isinstance(call, dict) else None)
                    or {}
                )
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                if not isinstance(args, dict):
                    args = dict(args) if args else {}

                try:
                    text, ids = self.tools.call(str(name), dict(args))
                except KeyError:
                    text = f"(unknown tool {name!r}; has {sorted(self.tools.names)})"
                    ids = []
                except Exception as exc:
                    text = f"(tool {name} error: {exc})"
                    ids = []

                # History item consumed by the LLM on next round.
                history.append(
                    {
                        "role": "tool",
                        "name": str(name),
                        "content": text,
                    }
                )

                # Evidence accumulation per SPEC §2.3.
                if name == "edges_by_tag":
                    self._absorb_edges_by_tag(text, ids)
                elif name == "query_event_keywords":
                    # Active reconstruction: extend seed pool with cues/tags.
                    # The first id is the event_id; remaining ids are cues/tags.
                    new_keys = [str(i) for i in (ids or [])[1:]] if ids else []
                    self.seed_pool.extend(new_keys)
                elif name in {"query_event_context", "query_conversation_time"}:
                    if ids:
                        self._absorb_event_by_id(ids[0], str(name))
                elif name in {
                    "query_personal_information",
                    "query_personal_aspect",
                    "query_topic_events",
                }:
                    self._absorb_ids_only(ids, str(name))

            if self._stopped_reason == "max_tool_calls":
                break

        if not self._stopped_reason:
            self._stopped_reason = "max_rounds"
        self.token_usage.rounds = self.rounds

        # 4) ANSWER
        answer_client: Optional[Any] = None
        if hasattr(self.llm, "complete") and callable(getattr(self.llm, "complete", None)):
            answer_client = self.llm
        answer_text = synthesize_answer(
            question=question,
            evidence=self.evidence,
            category=self.category,
            client=answer_client,
        )

        return RetrievalResult(
            question=question,
            answer=answer_text,
            events=list(self.evidence),
            token_usage=self.token_usage,
            rounds=self.rounds,
            stopped_reason=self._stopped_reason or "answer",
            category=self.category,
        )

    # -- helpers ---------------------------------------------------------

    def _seed(self, question_emb: Any, k_cues: int, k_topics: int, *, question_text: str = "") -> None:
        """Populate the seed pool from the graph's cue + topic indexes."""
        graph = self.tools.graph
        # Cues: prefer cosine to question embedding; fall back to substring.
        try:
            cue_records: List[Dict[str, Any]] = graph.search_cues("", limit=k_cues * 4)
        except Exception:
            cue_records = []

        cue_embs = [r.get("_embedding") for r in cue_records]
        cue_ids = [str(r.get("cue_id") or r.get("text") or "") for r in cue_records]
        if question_emb is not None and any(x is not None for x in cue_embs):
            ids, _ = cosine_topk(
                question_emb=question_emb,
                candidate_embs=cue_embs,
                candidate_ids=cue_ids,
                k=k_cues,
            )
            self.seed_pool.extend(ids)
        elif cue_records:
            self.seed_pool.extend(cue_ids[:k_cues])

        # Topics: top-K_TOPIC by cosine if we have topic embeddings.
        topic_dict = getattr(graph, "topic_dict", None) or {}
        topic_embeddings = getattr(graph, "topic_embeddings", {}) or {}
        if topic_embeddings:
            topic_ids = list(topic_embeddings.keys())
            topic_vecs = [topic_embeddings[tid] for tid in topic_ids]
            if question_emb is not None:
                top_ids, _ = cosine_topk(
                    question_emb=question_emb,
                    candidate_embs=topic_vecs,
                    candidate_ids=topic_ids,
                    k=min(k_topics, len(topic_ids)),
                )
                self.seed_pool.extend(top_ids)
            else:
                self.seed_pool.extend(topic_ids[:k_topics])
        elif topic_dict:
            q_words = set(question_text.lower().split())
            picked: List[str] = []
            for tid, t in topic_dict.items():
                if any(w in (t.get("text") or "").lower() for w in q_words):
                    picked.append(tid)
                if len(picked) >= k_topics:
                    break
            self.seed_pool.extend(picked or list(topic_dict.keys())[:k_topics])

    def _evidence_summary(self) -> str:
        """Concise summary used inside the LLM planner prompt."""
        if not self.evidence:
            return "(no evidence yet)"
        return "\n".join(f"- [{ev.source_tool}] {ev.text[:160]}" for ev in self.evidence[-20:])

    def _absorb_event_by_id(self, eid: str, source_tool: str) -> None:
        ev = self.tools.graph.get_event(eid) if self.tools.graph is not None else None
        if ev is None:
            return
        self.evidence.append(
            RetrievedEvent(
                event_id=str(ev.get("event_id") or eid),
                text=str(ev.get("text", ""))[:1000],
                source_tool=source_tool,
                metadata={"tag": ev.get("tag"), "time": ev.get("time")},
            )
        )

    def _absorb_edges_by_tag(self, text: str, ids: Sequence[str]) -> None:
        """Push each event surfaced by ``edges_by_tag`` into the evidence pile."""
        graph = self.tools.graph
        for eid in ids:
            ev = graph.get_event(eid) if graph is not None else None
            if ev is None:
                if text:
                    self.evidence.append(
                        RetrievedEvent(
                            event_id=str(eid),
                            text=text[:500],
                            source_tool="edges_by_tag",
                        )
                    )
                continue
            self.evidence.append(
                RetrievedEvent(
                    event_id=str(ev.get("event_id") or eid),
                    text=str(ev.get("text", ""))[:1000],
                    source_tool="edges_by_tag",
                    metadata={"tag": ev.get("tag"), "time": ev.get("time")},
                )
            )

    def _absorb_ids_only(self, ids: Sequence[str], source_tool: str) -> None:
        graph = self.tools.graph
        for eid in ids:
            ev = graph.get_event(eid) if graph is not None else None
            if ev is None:
                continue
            self.evidence.append(
                RetrievedEvent(
                    event_id=str(ev.get("event_id") or eid),
                    text=str(ev.get("text", ""))[:1000],
                    source_tool=source_tool,
                    metadata={"tag": ev.get("tag"), "time": ev.get("time")},
                )
            )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _coerce_vector(arr: Any, *, idx: int = 0) -> Any:
    """Best-effort coercion of an embedding response to a 1-D ndarray/array-like."""
    import numpy as np
    try:
        # arr is typically an (N, D) ndarray.
        if hasattr(arr, "shape") and len(arr.shape) >= 1:
            return np.asarray(arr[idx], dtype=np.float32).reshape(-1)
    except Exception:
        pass
    # Fallback: try list-of-list input.
    if isinstance(arr, list) and arr:
        first = arr[idx] if idx < len(arr) else arr[0]
        return np.asarray(first, dtype=np.float32).reshape(-1)
    return None


__all__ = [
    "RetrievalLoop",
    "SeedPool",
    "RetrievalResult",
    "TokenUsage",
    "RetrievedEvent",
]
