"""Shared dataclasses for the retrieval subsystem.

These are imported by :mod:`mragent_oss.retrieve.loop`, :mod:`mragent_oss.retrieve.tools`,
and :mod:`mragent_oss.retrieve.answer`, so they live in their own module to dodge
circular imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# Aliases shared by the loop, tools, and the MCP server.
EventDict = Dict[str, Any]   # serialised EpisodicNode / SemanticNode dict
ToolPayload = Tuple[str, List[str]]  # (text_payload, ids) — see SPEC §3.1


@dataclass
class TokenUsage:
    """Cumulative token accounting emitted by the loop."""

    prompt: int = 0
    completion: int = 0
    rounds: int = 0
    tool_calls: int = 0

    def add(self, prompt: int = 0, completion: int = 0) -> "TokenUsage":
        self.prompt += int(prompt)
        self.completion += int(completion)
        return self

    @property
    def total(self) -> int:
        return self.prompt + self.completion

    def to_dict(self) -> Dict[str, int]:
        return {
            "prompt": self.prompt,
            "completion": self.completion,
            "total": self.total,
            "rounds": self.rounds,
            "tool_calls": self.tool_calls,
        }


@dataclass
class RetrievedEvent:
    """One evidence item that survived the loop, ready for the final ANSWER prompt."""

    event_id: str
    text: str
    source_tool: str                 # "edges_by_tag", "query_conversation_time", etc.
    score: float = 0.0               # cosine score if ranked, else 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    """End-of-loop result handed back to the caller (CLI / MCP server / API)."""

    question: str
    answer: str
    events: List[RetrievedEvent] = field(default_factory=list)
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    rounds: int = 0
    stopped_reason: str = ""         # "no_tool_calls" | "max_rounds" | "max_tool_calls" | "answer"
    category: Optional[str] = None

    @property
    def retrieved_events(self) -> List[Dict[str, Any]]:
        """Backwards-compatible accessor kept verbatim from the SPEC API."""
        return [
            {
                "event_id": e.event_id,
                "text": e.text,
                "source_tool": e.source_tool,
                "score": e.score,
                **({"metadata": e.metadata} if e.metadata else {}),
            }
            for e in self.events
        ]
