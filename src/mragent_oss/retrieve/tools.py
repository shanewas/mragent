"""Retrieval tools — the 7 callables the LLM is allowed to invoke (SPEC §3.1).

Each tool returns a :data:`ToolPayload` ``(text_payload, ids)``:

- ``text_payload``: the human-readable string the LLM will see in the
  ``tool_result`` message. Always ends with the ids (so the LLM can refer
  to them on the next tool call), formatted as a bullet list.
- ``ids``: the structured list of event/value ids touched. The retrieval loop
  uses this to extend its seed pool (``query_event_keywords``) or to push
  evidence into the final answer (``edges_by_tag`` with rerank).

The dispatch is handled by :class:`ToolBridge`, which is the public handle
the :class:`RetrievalLoop` calls into. ``ToolBridge`` is also reused by the
HTTP / MCP servers (`mragent serve`, `mragent mcp`).

Storage adapter
---------------

The :class:`MemoryGraphProtocol` is a :pep:`544` Protocol that mirrors the
``MemoryGraph`` API Track A ships (per ``core/graph.py``). Tools only need
read access — never mutate the graph. ``recall``/``retain`` flows live in
``mragent_oss.api``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from .rerank import RERANK_LIMIT, cosine_topk, llm_rerank_events
from .types import EventDict, ToolPayload

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protocol for the graph the tools call into.
# ---------------------------------------------------------------------------


class _Rerankable(Protocol):
    """Subset of the LLM client used by ``edges_by_tag`` for the over-cap rerank."""

    def complete(
        self,
        *,
        system: str,
        user: str,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> Any:
        ...


class MemoryGraphProtocol(Protocol):
    """Read-only view of the CTC graph needed by the 7 tools."""

    # events
    def all_events(self, status: Optional[str] = None) -> List[EventDict]: ...
    def get_event(self, event_id: str) -> Optional[EventDict]: ...
    def all_topics(self) -> List[EventDict]: ...

    # indices
    def search_cues(self, query: str, limit: int = 80) -> List[EventDict]: ...
    def tags(self) -> List[str]: ...
    def persons(self) -> List[str]: ...
    def by_tag(self) -> Dict[str, List[str]]: ...
    def keys(self) -> Dict[str, EventDict]: ...


# ``MemoryGraph`` already exposes the indices we need; alias them here so the
# protocol adapter below is one-liner clean.
def _by_tag(graph: MemoryGraphProtocol) -> Dict[str, List[str]]:
    return graph.by_tag()  # type: ignore[attr-defined]


def _keys(graph: MemoryGraphProtocol) -> Dict[str, EventDict]:
    return graph.keys()  # type: ignore[attr-defined]


@dataclass
class ToolOutput:
    """A typed wrapper around the SPEC-mandated ``(text_payload, ids)`` tuple."""

    text: str
    ids: List[str]
    extras: Dict[str, Any] | None = None

    def as_payload(self) -> ToolPayload:
        return self.text, list(self.ids)


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


def event_by_tag(graph: MemoryGraphProtocol, key: str, tag: str) -> Tuple[List[str], List[EventDict]]:
    """Return ``(event_ids, events)`` matching ``(tag=tag, key=key)``.

    Adjacent to Track A's ``MemoryGraph.by_tag`` index.  We try ``by_tag`` first;
    if it has nothing we fall back to filtering all events by ``tag`` field.
    """
    by_tag = _by_tag(graph)
    ids: List[str] = list(by_tag.get(tag, []))
    if not ids:
        # Fallback: scan.
        ids = [
            str(e.get("event_id") or "")
            for e in graph.all_events()
            if e.get("tag") == tag and (not key or key.lower() in (e.get("text", "")).lower())
        ]
    events = [e for eid in ids if (e := graph.get_event(eid)) is not None]
    # Filter by `key` substring if caller provided one.
    if key:
        kl = key.lower()
        events = [e for e in events if kl in (e.get("text", "")).lower()]
    ids = [str(e.get("event_id") or "") for e in events]
    return ids, events


def query_conversation_time(graph: MemoryGraphProtocol, event_id: str) -> ToolPayload:
    """Return the timestamp / conversation_time of an event (no content)."""
    ev = graph.get_event(event_id)
    if not ev:
        return ToolOutput(text=f"(no event {event_id})", ids=[]).as_payload()
    text = (
        f"event_id={event_id}\n"
        f"time={ev.get('time') or 'unknown'}\n"
        f"conversation_time={ev.get('conversation_time') or 'unknown'}\n"
        f"text={ev.get('text', '')[:200]}"
    )
    return ToolOutput(text=text, ids=[event_id]).as_payload()


def query_event_keywords(graph: MemoryGraphProtocol, event_id: str) -> ToolPayload:
    """Return all cues / tags that point at ``event_id`` — the active-reconstruction hook.

    The retrieval loop extends the seed pool with these keys after the call returns.
    """
    ev = graph.get_event(event_id)
    if not ev:
        return ToolOutput(text=f"(no event {event_id})", ids=[]).as_payload()

    # Reverse index: cue -> [event_id]; we need the inverse [event_id] -> [cue].
    by_tag = _by_tag(graph)
    tags: List[str] = [t for t, ids in by_tag.items() if event_id in ids]
    # Also scan `keys` for cues whose tag_dict links to this event.
    keys_index = _keys(graph)
    cues: List[str] = []
    for cue_text, cue_dict in keys_index.items():
        for _t, value_ids in (cue_dict.get("tag_dict") or {}).items():
            if event_id in value_ids and cue_text not in cues:
                cues.append(cue_text)
    if ev.get("tag"):
        tags = list(dict.fromkeys([*(tags or []), ev["tag"]]))
    text_lines = [f"event_id={event_id}"]
    if cues:
        text_lines.append("keywords=" + ", ".join(cues[:20]))
    if tags:
        text_lines.append("tags=" + ", ".join(tags[:20]))
    text_lines.append(f"text={ev.get('text', '')[:300]}")
    return ToolOutput(
        text="\n".join(text_lines),
        ids=[event_id, *cues, *tags],
    ).as_payload()


def query_event_context(
    graph: MemoryGraphProtocol,
    event_id: str,
    window: int = 2,
) -> ToolPayload:
    """Surrounding ``window`` turns + origin list — best-effort given the CTC index.

    The CTC graph doesn't always carry full turn transcripts; we approximate
    by ``origin`` (dialogue id) + ordering by ``conversation_time`` when available.
    """
    ev = graph.get_event(event_id)
    if not ev:
        return ToolOutput(text=f"(no event {event_id})", ids=[]).as_payload()
    origin = ev.get("origin") or ""
    candidates: List[EventDict] = []
    if origin:
        for e in graph.all_events():
            if e.get("origin") == origin and e.get("event_id") != event_id:
                candidates.append(e)
    else:
        candidates = [e for e in graph.all_events() if e.get("event_id") != event_id]

    # Order by conversation_time when available, then take a window.
    def _ts(e: EventDict) -> str:
        return e.get("conversation_time") or e.get("time") or ""

    candidates.sort(key=_ts)
    n = max(1, window)
    if origin:
        # Keep events from the same dialogue, ordered around the target.
        same_dialogue = [c for c in candidates if c.get("origin") == origin]
        idx = next(
            (i for i, c in enumerate(same_dialogue) if c.get("event_id") == event_id),
            len(same_dialogue) // 2,
        )
        lo = max(0, idx - n)
        hi = min(len(same_dialogue), idx + n + 1)
        window_events = same_dialogue[lo:hi]
    else:
        window_events = candidates[: 2 * n]

    lines = [
        f"context event_id={event_id}",
        f"origin={origin}",
    ]
    ids = [event_id]
    for w in window_events:
        ids.append(w["event_id"])
        lines.append(
            f"- [{w.get('conversation_time') or '?'}] {w.get('text', '')[:200]}"
        )
    return ToolOutput(text="\n".join(lines), ids=ids).as_payload()


def query_personal_information(graph: MemoryGraphProtocol, person: str) -> ToolPayload:
    """All semantic nodes whose ``person`` matches (case-insensitive contains)."""
    target = person.strip().lower()
    matches: List[EventDict] = []
    for e in graph.all_events():
        # Some STORAGE writers stash semantic nodes on the episodic layer; the
        # graph distinguishes by `kind` or by the existence of `person`.
        if isinstance(e.get("person"), str) and target in e["person"].lower():
            matches.append(e)
    if not matches:
        # Fall back to substring match in event text.
        matches = [
            e for e in graph.all_events()
            if target in (e.get("person") or "").lower()
            or (target in (e.get("text", "")).lower() and not e.get("tag"))
        ]
    lines = [f"person={person}"]
    ids: List[str] = []
    for e in matches[:30]:
        ids.append(e.get("event_id", ""))
        lines.append(f"- [{e.get('event_id', '?')}] {e.get('text', '')[:200]}")
    if not matches:
        lines.append("(no personal information found)")
    return ToolOutput(text="\n".join(lines), ids=ids).as_payload()


def query_personal_aspect(graph: MemoryGraphProtocol, person: str, aspect: str) -> ToolPayload:
    """Semantic nodes matching ``person`` + ``aspect`` substring (any tag/text)."""
    pl = person.strip().lower()
    al = aspect.strip().lower()
    matches: List[EventDict] = []
    for e in graph.all_events():
        e_text = (e.get("text") or "").lower()
        e_tag = (e.get("tag") or "").lower()
        e_person = (e.get("person") or "").lower()
        if pl in e_person and (al in e_text or al in e_tag):
            matches.append(e)
        elif pl in e_text and al in e_text:
            matches.append(e)
    lines = [f"person={person} aspect={aspect}"]
    ids: List[str] = []
    for e in matches[:30]:
        ids.append(e.get("event_id", ""))
        lines.append(f"- [{e.get('event_id', '?')}] {e.get('text', '')[:200]}")
    if not matches:
        lines.append("(no aspect information found)")
    return ToolOutput(text="\n".join(lines), ids=ids).as_payload()


def query_topic_events(graph: MemoryGraphProtocol, topic: str) -> ToolPayload:
    """Return events whose ``tag`` contains the topic word OR are listed in any topic node whose text contains it."""
    target = topic.strip().lower()
    topic_nodes = graph.all_topics()
    event_ids: List[str] = []
    for t in topic_nodes:
        if target in (t.get("text") or "").lower():
            event_ids.extend([str(x) for x in (t.get("event_list") or [])])
    for e in graph.all_events():
        eid = str(e.get("event_id") or "")
        if target in (e.get("tag") or "").lower() and eid and eid not in event_ids:
            event_ids.append(eid)
    events = [e for eid in event_ids if (e := graph.get_event(eid)) is not None]
    lines = [f"topic={topic} count={len(events)}"]
    for e in events[:30]:
        eid = str(e.get("event_id") or "?")
        lines.append(f"- [{eid}] {e.get('text', '')[:200]}")
    return ToolOutput(
        text="\n".join(lines),
        ids=[str(e.get("event_id") or "") for e in events],
    ).as_payload()


def query_edges_by_tag(
    graph: MemoryGraphProtocol,
    tag: str,
    key: str = "",
    note: str = "",
    *,
    question_emb: Optional[np.ndarray] = None,
    llm: Optional[_Rerankable] = None,
    rerank_limit: int = RERANK_LIMIT,
    rerank_k: int = 20,
) -> ToolPayload:
    """SPEC §3.1 ``edges_by_tag(tag, key, note)``.

    1. Resolve ``(tag, key)`` against ``by_tag`` (and scan if empty).
    2. If more than ``RERANK_LIMIT=20`` ids are returned AND a question
       embedding is available, rerank by cosine to ``question_emb`` and trim
       to top-K2=20. Falls back to LLM rerank if cosine + LLM are both
       supplied but cosine is empty (e.g. all-zero embeddings).
    """
    ids, events = event_by_tag(graph, key=key, tag=tag)
    overflowed = len(ids) > rerank_limit
    if overflowed and events and question_emb is not None:
        embs = [e.get("embedding") for e in events]
        if any(emb is not None for emb in embs):
            new_ids, _ = cosine_topk(
                question_emb=question_emb,
                candidate_embs=embs,
                candidate_ids=[str(e.get("event_id") or "") for e in events],
                k=rerank_k,
            )
            if new_ids:
                ids = new_ids
                events = [e for e in events if e.get("event_id") in set(ids)]
        elif llm is not None:
            reranked = llm_rerank_events(
                question=note or key or tag,
                candidates=[{"id": str(e.get("event_id") or ""), "text": e.get("text", ""), "embedding": e.get("embedding")} for e in events],
                llm=llm,
                k=rerank_k,
            )
            if reranked:
                ids = reranked
                events = [e for e in events if e.get("event_id") in set(ids)]
    elif overflowed and events and llm is not None:
        # No embeddings — try LLM rerank.
        reranked = llm_rerank_events(
            question=note or key or tag,
            candidates=[{"id": str(e.get("event_id") or ""), "text": e.get("text", "")} for e in events],
            llm=llm,
            k=rerank_k,
        )
        if reranked:
            ids = reranked
            events = [e for e in events if e.get("event_id") in set(ids)]
    # Else: keep the original (deterministic) ordering.

    lines = [f"tag={tag} key={key} note={note}"]
    if overflowed:
        lines.append(f"(reranked to top {rerank_k} of {len(events)})")
    for e in events[:30]:
        eid = str(e.get("event_id") or "?")
        lines.append(f"- [{eid}] {e.get('text', '')[:200]}")
    return ToolOutput(text="\n".join(lines), ids=ids).as_payload()


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


ToolFn = Callable[..., ToolPayload]


@dataclass
class ToolBridge:
    """Dispatch table for the 7 retrieval tools.

    The :class:`RetrievalLoop` holds one of these. Tests inject their own
    graph mock; production wires it up from the real ``MemoryGraph``.
    """

    graph: MemoryGraphProtocol
    question_emb: Optional[np.ndarray] = None
    llm: Optional[_Rerankable] = None
    rerank_limit: int = RERANK_LIMIT

    # registry: name -> python callable (pure functions above)
    REGISTRY: Dict[str, ToolFn] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        # Lazy class-level dict so the registry survives re-instantiation.
        if ToolBridge.REGISTRY is None:
            ToolBridge.REGISTRY = {
                "edges_by_tag": self._wrap_edges_by_tag,
                "query_conversation_time": self._wrap_query_conversation_time,
                "query_event_keywords": self._wrap_query_event_keywords,
                "query_event_context": self._wrap_query_event_context,
                "query_personal_information": self._wrap_query_personal_information,
                "query_personal_aspect": self._wrap_query_personal_aspect,
                "query_topic_events": self._wrap_query_topic_events,
            }

    @property
    def names(self) -> List[str]:
        return list((ToolBridge.REGISTRY or self.REGISTRY).keys())

    def call(self, name: str, args: Dict[str, Any]) -> ToolPayload:
        registry = ToolBridge.REGISTRY or self.REGISTRY
        if name not in registry:
            raise KeyError(f"unknown tool {name!r}; have {sorted(registry)}")
        return registry[name](**args)

    # --- wrappers ---------------------------------------------------------

    def _wrap_edges_by_tag(self, tag: str, key: str = "", note: str = "", **_unused: Any) -> ToolPayload:
        return query_edges_by_tag(
            self.graph, tag=tag, key=key, note=note,
            question_emb=self.question_emb, llm=self.llm,
            rerank_limit=self.rerank_limit,
        )

    def _wrap_query_conversation_time(self, event_id: str, **_unused: Any) -> ToolPayload:
        return query_conversation_time(self.graph, event_id=event_id)

    def _wrap_query_event_keywords(self, event_id: str, **_unused: Any) -> ToolPayload:
        return query_event_keywords(self.graph, event_id=event_id)

    def _wrap_query_event_context(self, event_id: str, **_unused: Any) -> ToolPayload:
        return query_event_context(self.graph, event_id=event_id)

    def _wrap_query_personal_information(self, person: str, **_unused: Any) -> ToolPayload:
        return query_personal_information(self.graph, person=person)

    def _wrap_query_personal_aspect(self, person: str, aspect: str, **_unused: Any) -> ToolPayload:
        return query_personal_aspect(self.graph, person=person, aspect=aspect)

    def _wrap_query_topic_events(self, topic: str, **_unused: Any) -> ToolPayload:
        return query_topic_events(self.graph, topic=topic)

    # --- schema -----------------------------------------------------------

    @staticmethod
    def tool_schemas() -> List[Dict[str, Any]]:
        """JSON-Schema-ish hand-rolled descriptors for the OpenAI tool-calling API.

        Tracks the SPEC §3.1 contract; if you add an LLM-side tool, also add it
        in :file:`src/mragent/llm/prompts.py` and :file:`src/mragent/mcp_server.py`.
        """
        return [
            {
                "name": "edges_by_tag",
                "description": (
                    "Look up events by (tag, key). Returns ids and a text dump. "
                    "If the match set exceeds 20 the top 20 by relevance to the "
                    "question embedding are kept."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tag": {"type": "string", "description": "tag on the edge, e.g. 'birthday'"},
                        "key": {"type": "string", "description": "cue / substring filter", "default": ""},
                        "note": {"type": "string", "description": "free-text note for the rerank LLM", "default": ""},
                    },
                    "required": ["tag"],
                },
            },
            {
                "name": "query_conversation_time",
                "description": "Return the time / conversation_time for an event_id.",
                "parameters": {
                    "type": "object",
                    "properties": {"event_id": {"type": "string"}},
                    "required": ["event_id"],
                },
            },
            {
                "name": "query_event_keywords",
                "description": (
                    "Return all keywords / cues / tags that point at the event. "
                    "Active-reconstruction hook: the retrieval loop will extend its "
                    "seed pool with these keys automatically."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {"event_id": {"type": "string"}},
                    "required": ["event_id"],
                },
            },
            {
                "name": "query_event_context",
                "description": "Return the ±2 surrounding turns of a conversation plus the origin list.",
                "parameters": {
                    "type": "object",
                    "properties": {"event_id": {"type": "string"}},
                    "required": ["event_id"],
                },
            },
            {
                "name": "query_personal_information",
                "description": "Return all semantic memories about a person.",
                "parameters": {
                    "type": "object",
                    "properties": {"person": {"type": "string"}},
                    "required": ["person"],
                },
            },
            {
                "name": "query_personal_aspect",
                "description": "Return semantic memories filtered by person + a sub-aspect (e.g. 'job', 'food').",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "person": {"type": "string"},
                        "aspect": {"type": "string"},
                    },
                    "required": ["person", "aspect"],
                },
            },
            {
                "name": "query_topic_events",
                "description": "Return events whose tag or topic summary matches the topic name.",
                "parameters": {
                    "type": "object",
                    "properties": {"topic": {"type": "string"}},
                    "required": ["topic"],
                },
            },
        ]


__all__ = [
    "ToolBridge",
    "ToolOutput",
    "ToolPayload",
    "MemoryGraphProtocol",
    "edges_by_tag" if False else "query_edges_by_tag",  # keep original name
    "event_by_tag",
    "query_conversation_time",
    "query_event_keywords",
    "query_event_context",
    "query_personal_information",
    "query_personal_aspect",
    "query_topic_events",
]
