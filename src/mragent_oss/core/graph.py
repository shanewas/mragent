"""
Core data model for MRAgent-OSS v0.1.

Implements the Cue-Tag-Content (CTC) graph from arXiv:2606.06036 §2.1:

    M = (C, V, R)        — three node types, single edge relation (c, g, v)
    C  = CueNode          — associative label, keyed by text
    V  = EpisodicNode, SemanticNode, TopicNode — content payloads
    R  = Link             — (cue, tag, value) triplet

The :class:`MemoryGraph` wrapper holds the runtime index dicts from
POSITION-A1-MINIMAL-V0.1.md (keys, episode_events, episode_links,
key_to_values, event_to_keys, by_tag, by_key, tag_list, topic_dict,
persona_list, topic_embeddings) so the retrieval loop can be served
in O(1) lookups by either the cue, the event, or the tag.

Each node carries :py:meth:`to_dict` / :py:meth:`from_dict` for SQLite
serialization — embeddings are stored as raw ``bytes`` (little-endian
float32) so the storage layer never has to know about numpy.
"""

from __future__ import annotations

import enum
import time as _time
import uuid
from typing import Any, Dict, List, Optional
import base64

import numpy as np
from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class MemoryStatus(str, enum.Enum):
    """Lifecycle of a memory (see SPEC.md §2.4 — post-loop pruning)."""

    TENTATIVE = "tentative"   # reasoning-branch scratch; excluded by default recall
    CONFIRMED = "confirmed"   # persisted knowledge; included by default recall
    PRUNED = "pruned"         # removed (audit trail in prune_log table)


# ---------------------------------------------------------------------------
# Node types
# ---------------------------------------------------------------------------


class _NodeBase(BaseModel):
    """Common serialization helpers for every CTC node."""

    model_config = {"arbitrary_types_allowed": True}

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-safe dict; embeddings become a tagged byte payload."""
        # mode="python" preserves python objects (np.ndarray stays as ndarray);
        # we then handle the embedding manually and JSON-encode the rest.
        d = self.model_dump(mode="python")
        emb = d.get("embedding")
        if isinstance(emb, np.ndarray):
            arr = np.asarray(emb, dtype=np.float32)
            d["embedding"] = {"__ndarray__": True, "data_b64": base64.b64encode(arr.tobytes()).decode("ascii"), "shape": list(arr.shape)}
        elif isinstance(emb, list) and emb and not isinstance(emb[0], (int, float, str, bool, type(None))):
            arr = np.asarray(emb, dtype=np.float32)
            d["embedding"] = {"__ndarray__": True, "data_b64": base64.b64encode(arr.tobytes()).decode("ascii"), "shape": list(arr.shape)}
        elif isinstance(emb, list):
            # Plain list of numbers — leave as-is (JSON serialisable).
            pass
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "_NodeBase":
        """Inverse of :py:meth:`to_dict` — rehydrates numpy embeddings."""
        d = dict(data)
        emb_obj = d.get("embedding")
        if isinstance(emb_obj, dict) and emb_obj.get("__ndarray__"):
            shape = tuple(emb_obj["shape"])
            raw = base64.b64decode(emb_obj["data_b64"]) if "data_b64" in emb_obj else emb_obj["data"]
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
            d["embedding"] = arr
        return cls.model_validate(d)


class CueNode(_NodeBase):
    """A cue — associative index label in the CTC graph.

    Field names follow A1's spec verbatim:

    * ``cue_id`` — primary key.
    * ``text``   — the cue string (lowercased, trimmed by the graph).
    * ``tag_list`` — ordered list of tags on outgoing edges.
    * ``tag_dict`` — ``tag -> [event_id]`` map (the "values" half of CTC).
    """

    cue_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    text: str
    tag_list: List[str] = Field(default_factory=list)
    tag_dict: Dict[str, List[str]] = Field(default_factory=dict)

    @field_validator("text")
    @classmethod
    def _strip_text(cls, v: str) -> str:
        return v.strip().lower()


class EpisodicNode(_NodeBase):
    """An episodic content node — one fact/event extracted from a dialogue.

    Carries the embedding so the retrieval loop can do vector search
    without an external index. ``status`` defaults to :py:attr:`MemoryStatus.CONFIRMED`
    because :py:meth:`Memory.retain` is the public commitment verb.
    """

    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    text: str
    time: Optional[str] = None                       # ISO date string
    tag: Optional[str] = None
    origin: Optional[str] = None                     # dialogue_id, free text, etc.
    conversation_time: Optional[str] = None
    embedding: Optional[np.ndarray] = None
    status: MemoryStatus = MemoryStatus.CONFIRMED
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=_time.time)


class SemanticNode(_NodeBase):
    """A semantic content node — a person-anchored fact (e.g. "Nate: lives in Paris")."""

    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    person: str
    text: str
    tag: Optional[str] = None
    origin: Optional[str] = None
    embedding: Optional[np.ndarray] = None
    status: MemoryStatus = MemoryStatus.CONFIRMED
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=_time.time)


class TopicNode(_NodeBase):
    """A topic — a summary cluster of events.

    Has its own embedding (the *topic embedding* from REWRITE stage) and
    a pointer list ``event_list`` of episodic nodes it summarises.
    """

    topic_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    text: str
    event_list: List[str] = Field(default_factory=list)
    embedding: Optional[np.ndarray] = None
    created_at: float = Field(default_factory=_time.time)


class Link(BaseModel):
    """A single (cue, tag, value) edge in the CTC graph.

    ``value_id`` may point at any of the three content types — the graph
    wrapper stores the typed node by id and resolves at lookup time.
    """

    link_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    cue_id: str
    tag: str
    value_id: str
    value_kind: str = "event"   # one of: "event", "semantic", "topic"
    weight: float = 1.0
    created_at: float = Field(default_factory=_time.time)

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Link":
        return cls.model_validate(data)


# ---------------------------------------------------------------------------
# Graph wrapper
# ---------------------------------------------------------------------------


class MemoryGraph(BaseModel):
    """In-memory CTC graph plus all the index dicts the retrieval loop needs.

    A1's design concession was that the graph must keep its index dicts
    *inside* the wrapper so the storage layer can dump and rehydrate
    them atomically. We honour that — :py:meth:`to_dict` and
    :py:meth:`from_dict` round-trip the full structure.

    Index inventory (verbatim from A1 §7.1 + SPEC.md §2.1):

    ================= =========================================================
    ``keys``          ``Dict[cue_text, CueNode]`` — primary cue index
    ``episode_events`` ``Dict[event_id, EpisodicNode]``
    ``episode_links`` ``Dict[event_id, List[Link]]`` — links grouped by event
    ``key_to_values`` ``Dict[cue_id, List[value_id]]`` — reverse index
    ``event_to_keys`` ``Dict[event_id, List[cue_id]]`` — reverse index
    ``by_tag``        ``Dict[tag, List[event_id]]`` — tag → events
    ``by_key``        ``Dict[cue_id, List[event_id]]`` — alias of key_to_values
    ``tag_list``      ``List[str]`` — distinct tag vocabulary
    ``topic_dict``    ``Dict[topic_id, TopicNode]``
    ``persona_list``  ``List[str]`` — distinct persons in semantic nodes
    ``topic_embeddings`` ``Dict[topic_id, np.ndarray]`` — fast top-K
    ================= =========================================================
    """

    # We store raw Pydantic model instances (and Link objects) in the
    # index dicts for ergonomic access; serialisation happens at the
    # storage boundary. ``Dict[str, Any]`` keeps pydantic happy.
    model_config = {"arbitrary_types_allowed": True}

    keys: Dict[str, Any] = Field(default_factory=dict)            # cue_text -> CueNode
    episode_events: Dict[str, Any] = Field(default_factory=dict)  # event_id -> EpisodicNode
    semantic_events: Dict[str, Any] = Field(default_factory=dict) # semantic_id -> SemanticNode
    episode_links: Dict[str, List[Any]] = Field(default_factory=dict)  # event_id -> [Link, ...]
    key_to_values: Dict[str, List[str]] = Field(default_factory=dict)  # cue_id -> [value_id]
    event_to_keys: Dict[str, List[str]] = Field(default_factory=dict)  # event_id -> [cue_id]
    by_tag: Dict[str, List[str]] = Field(default_factory=dict)        # tag -> [event_id]
    by_key: Dict[str, List[str]] = Field(default_factory=dict)        # cue_id -> [event_id]
    tag_list: List[str] = Field(default_factory=list)
    topic_dict: Dict[str, Any] = Field(default_factory=dict)       # topic_id -> TopicNode
    persona_list: List[str] = Field(default_factory=list)
    topic_embeddings: Dict[str, List[float]] = Field(default_factory=dict)  # topic_id -> flat list

    # ---------- mutation helpers ----------

    def add_event(
        self,
        text: str,
        tag: Optional[str] = None,
        time: Optional[str] = None,
        origin: Optional[str] = None,
        conversation_time: Optional[str] = None,
        embedding: Optional[np.ndarray] = None,
        status: MemoryStatus = MemoryStatus.CONFIRMED,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> EpisodicNode:
        """Add an episodic node; returns the :class:`EpisodicNode` instance.

        We keep the raw Pydantic model in the in-memory index dicts so
        callers can call :py:meth:`EpisodicNode.to_dict` themselves
        when they need a JSON-safe form. Storage serialisation happens
        on the way to SQLite (see :py:meth:`SQLiteStorage.save_graph`).
        """
        node = EpisodicNode(
            text=text,
            tag=tag,
            time=time,
            origin=origin,
            conversation_time=conversation_time,
            embedding=embedding,
            status=status,
            metadata=metadata or {},
        )
        self.episode_events[node.event_id] = node
        self.episode_links[node.event_id] = []
        self.event_to_keys[node.event_id] = []
        if tag:
            self._register_tag(tag)
            self.by_tag.setdefault(tag, []).append(node.event_id)
        return node

    def add_semantic(
        self,
        person: str,
        text: str,
        tag: Optional[str] = None,
        origin: Optional[str] = None,
        embedding: Optional[np.ndarray] = None,
        status: MemoryStatus = MemoryStatus.CONFIRMED,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SemanticNode:
        node = SemanticNode(
            person=person, text=text, tag=tag, origin=origin,
            embedding=embedding, status=status, metadata=metadata or {},
        )
        self.semantic_events[node.event_id] = node
        if tag:
            self._register_tag(tag)
            self.by_tag.setdefault(tag, []).append(node.event_id)
        if person and person not in self.persona_list:
            self.persona_list.append(person)
        return node

    def add_topic(
        self,
        text: str,
        event_list: Optional[List[str]] = None,
        embedding: Optional[np.ndarray] = None,
    ) -> TopicNode:
        node = TopicNode(text=text, event_list=event_list or [], embedding=embedding)
        self.topic_dict[node.topic_id] = node
        if embedding is not None:
            arr = np.asarray(embedding, dtype=np.float32)
            self.topic_embeddings[node.topic_id] = arr.reshape(-1).tolist()
        return node

    def add_cue(self, text: str) -> CueNode:
        """Add (or fetch) a cue by text; returns the :class:`CueNode` instance."""
        text = text.strip().lower()
        if not text:
            raise ValueError("cue text must be non-empty")
        existing = self.keys.get(text)
        if existing is not None:
            return existing
        cue = CueNode(text=text)
        self.keys[text] = cue
        self.key_to_values[cue.cue_id] = []
        self.by_key[cue.cue_id] = []
        return cue

    def link(self, cue_text: str, value_id: str, tag: str, value_kind: str = "event", weight: float = 1.0) -> str:
        """Create a Link(cue, tag, value); updates all reverse indexes."""
        cue = self.add_cue(cue_text)
        cue_id = cue.cue_id
        link = Link(cue_id=cue_id, tag=tag, value_id=value_id, value_kind=value_kind, weight=weight)
        link_id = link.link_id

        # forward: text -> cue (mutate the CueNode in place)
        if tag not in cue.tag_list:
            cue.tag_list.append(tag)
        cue.tag_dict.setdefault(tag, []).append(value_id)

        # by_tag
        self._register_tag(tag)
        if value_id not in self.by_tag.setdefault(tag, []):
            self.by_tag[tag].append(value_id)

        # by_key / key_to_values
        if value_id not in self.key_to_values.setdefault(cue_id, []):
            self.key_to_values[cue_id].append(value_id)
            self.by_key.setdefault(cue_id, []).append(value_id)

        # event_to_keys (only for events; semantic/topic reverse is keyed separately)
        if value_kind == "event":
            self.event_to_keys.setdefault(value_id, []).append(cue_id)
            self.episode_links.setdefault(value_id, []).append(link)

        return link_id

    def get_event(self, event_id: str) -> Optional[EpisodicNode]:
        return self.episode_events.get(event_id)

    def get_cue(self, cue_text: str) -> Optional[CueNode]:
        return self.keys.get(cue_text.strip().lower())

    def get_topic(self, topic_id: str) -> Optional[TopicNode]:
        return self.topic_dict.get(topic_id)

    def all_events(self, status: Optional[MemoryStatus] = None) -> List[Any]:
        """Return all episodic nodes, optionally filtered by status.

        Tolerates both Pydantic model instances and dicts (post JSON
        deserialisation) so the storage round-trip is loss-free.
        """
        events = list(self.episode_events.values())
        if status is None:
            return events
        target = status.value if hasattr(status, "value") else str(status)
        out = []
        for e in events:
            ev_status = getattr(e, "status", None)
            if ev_status is None and isinstance(e, dict):
                ev_status = e.get("status", "confirmed")
            ev_str = ev_status.value if hasattr(ev_status, "value") else str(ev_status)
            if ev_str == target:
                out.append(e)
        return out

    def all_topics(self) -> List[TopicNode]:
        return list(self.topic_dict.values())

    def search_cues(self, query: str, limit: int = 80) -> List[CueNode]:
        """Naive cue search: substring + token overlap. Retrieval loop
        will replace this with embedding top-K (Track B's job)."""
        q = query.strip().lower()
        if not q:
            return []
        q_tokens = set(q.split())
        scored: List[tuple[float, CueNode]] = []
        for cue_text, cue in self.keys.items():
            score = 0.0
            if q in cue_text:
                score += 2.0
            c_tokens = set(cue_text.split())
            score += len(q_tokens & c_tokens) * 0.5
            if score > 0:
                scored.append((score, cue))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored[:limit]]

    def tags(self) -> List[str]:
        return list(self.tag_list)

    def persons(self) -> List[str]:
        return list(self.persona_list)

    # ---------- internals ----------

    def _register_tag(self, tag: str) -> None:
        if tag and tag not in self.tag_list:
            self.tag_list.append(tag)

    # ---------- round-trip ----------

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the full graph to a dict (embeddings as lists)."""
        # model_dump(mode="json") fails on numpy.ndarray; walk every index
        # and use each node's own to_dict() which already converts ndarray
        # embeddings to a JSON-safe tagged byte payload.
        def _serialise_index(d: Dict[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            for k, v in d.items():
                if isinstance(v, BaseModel):
                    out[k] = v.to_dict()
                elif isinstance(v, np.ndarray):
                    out[k] = v.tolist()
                else:
                    out[k] = v
            return out

        return {
            "keys": _serialise_index(self.keys),
            "episode_events": _serialise_index(self.episode_events),
            "semantic_events": _serialise_index(self.semantic_events),
            "episode_links": {
                eid: [ld.to_dict() if isinstance(ld, BaseModel) else ld for ld in links]
                for eid, links in self.episode_links.items()
            },
            "key_to_values": self.key_to_values,
            "event_to_keys": self.event_to_keys,
            "by_tag": self.by_tag,
            "by_key": self.by_key,
            "tag_list": self.tag_list,
            "topic_dict": _serialise_index(self.topic_dict),
            "persona_list": self.persona_list,
            "topic_embeddings": {
                tid: (emb.tolist() if isinstance(emb, np.ndarray) else emb)
                for tid, emb in self.topic_embeddings.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MemoryGraph":
        g = cls.model_validate(data)
        # Rehydrate topic_embeddings into the correct shape.
        for tid, emb in list(g.topic_embeddings.items()):
            arr = np.asarray(emb, dtype=np.float32)
            g.topic_embeddings[tid] = arr.reshape(-1).tolist()
        return g
