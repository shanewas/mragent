"""Track B retrieval subsystem.

Public surface:

- :class:`RetrievalLoop` — the active reconstruction tool-calling loop (SPEC §2.3).
- :class:`LLMAdapter` — adapts Track A's ``LLMClient`` (chat-only) to Track B's
  ``plan`` / ``complete`` interface.
- :class:`ToolBridge` — dispatch table that wraps all 7 retrieval tools.
- :func:`cosine_topk`, :func:`llm_rerank_events` — re-ranking helpers.
- :func:`synthesize_answer` — final answer formatter (per-category).
- :data:`TokenUsage`, :class:`RetrievalResult` — public dataclasses for callers.

The loop drives an OpenAI-compatible ``LLMClient`` (Track A) via
:class:`LLMAdapter`, which formats loop prompts and parses OpenAI tool calls.
All callables are unit-testable with mock clients.
"""

from __future__ import annotations

from .answer import synthesize_answer
from .llm_adapter import AnswerResult, LLMAdapter, PlanResult
from .loop import RetrievalLoop, RetrievalResult, SeedPool, TokenUsage
from .rerank import cosine_topk, llm_rerank_events
from .tools import ToolBridge, ToolOutput
from .types import RetrievedEvent

__all__ = [
    "AnswerResult",
    "LLMAdapter",
    "PlanResult",
    "RetrievedEvent",
    "RetrievalLoop",
    "RetrievalResult",
    "SeedPool",
    "TokenUsage",
    "ToolBridge",
    "ToolOutput",
    "cosine_topk",
    "llm_rerank_events",
    "synthesize_answer",
]
