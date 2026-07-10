"""Adapter shim: Track B's loop expects a ``plan()`` + ``complete()`` interface;
Track A's :class:`mragent_oss.llm.client.LLMClient` exposes ``chat(messages, tools)``
returning a :class:`ChatResponse`.

:class:`LLMAdapter` wraps a Track A client and exposes both interfaces used by:

- :class:`mragent_oss.retrieve.loop.RetrievalLoop` (calls ``plan`` / ``complete``)
- :class:`mragent_oss.retrieve.answer.synthesize_answer` (calls ``complete``)

If you want to plug in a non-Track-A LLM (raw OpenAI, Anthropic SDK, …), you
only need to satisfy the ``plan`` / ``complete`` pair. The whole loop is
mock-testable that way (see ``tests/test_loop.py``).
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .types import TokenUsage

logger = logging.getLogger(__name__)


@dataclass
class PlanResult:
    """The shape :class:`RetrievalLoop` reads out of an LLM turn."""

    tool_calls: List[Dict[str, Any]] = field(default_factory=list)  # [{name, args}]
    content: str = ""                                              # free-form LLM text (often empty for tool turns)
    raw: Any = None                                                # original ChatResponse or whatever the LLM returned
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class AnswerResult:
    text: str = ""
    raw: Any = None
    prompt_tokens: int = 0
    completion_tokens: int = 0


def _is_track_a_chat_response(obj: Any) -> bool:
    return obj is not None and hasattr(obj, "tool_calls") and hasattr(obj, "content")


class LLMAdapter:
    """Adapt Track A's :class:`LLMClient` into Track B's ``plan`` / ``complete`` API.

    The adapter is intentionally thin: it formats the Track B loop's prompt
    structure into OpenAI-style ``messages`` + ``tools`` and decodes the
    response back into a :class:`PlanResult`.
    """

    def __init__(self, client: Any, *, prompt_module: Any = None) -> None:
        # Lazy import so importing this module never fails on a partial install.
        self.client = client
        try:
            from mragent_oss.llm import prompts as _prompts  # type: ignore
            self.prompts = _prompts
        except Exception:  # pragma: no cover - Track A still landing
            self.prompts = prompt_module  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # plan
    # ------------------------------------------------------------------

    def plan(
        self,
        *,
        question: str,
        history: Sequence[Dict[str, Any]],
        seed_pool: Sequence[str],
        tools: Sequence[Dict[str, Any]],
        evidence_summary: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> PlanResult:
        """Plan a round of tool calls (or final answer if the LLM emits 0).

        ``tools`` is the OpenAI tool-schema list (from ``ToolBridge.tool_schemas()``).
        ``history`` is the running list of ``{"role": "tool", "name": ..., "content": ...}``
        messages; we append the new user instruction before each call.
        """
        system = getattr(self.prompts, "TOOL_CALL_SYSTEM_PROMPT", "You are a tool-using agent.")
        seed_pool_str = ", ".join(list(seed_pool)[:40]) or "(none)"
        category = (extra or {}).get("category")
        user = (
            f"Question: {question}\n"
            f"Category: {category or '(none)'}\n"
            f"Seed pool (cues/topics to start from): {seed_pool_str}\n"
            f"Evidence so far:\n{evidence_summary}\n\n"
            "Emit tool calls (one batch) to gather more evidence, OR emit zero tool "
            "calls if you can answer now."
        )
        messages: List[Dict[str, Any]] = [{"role": "system", "content": system}]
        for h in history:
            if isinstance(h, dict):
                messages.append(h)
            else:
                messages.append({"role": "tool", "content": str(h)})
        messages.append({"role": "user", "content": user})

        try:
            resp = self.client.chat(messages=messages, tools=list(tools), tool_choice="auto")
        except Exception as exc:  # pragma: no cover - network failure
            logger.warning("LLMAdapter.plan: chat() failed (%s); returning empty plan", exc)
            return PlanResult(tool_calls=[], content="")

        return _plan_from_response(resp)

    # ------------------------------------------------------------------
    # complete
    # ------------------------------------------------------------------

    def complete(
        self,
        *,
        system: str,
        user: str,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> AnswerResult:
        """Run the ANSWER prompt to synthesize the final response.

        ``response_format`` is forwarded to Track A's ``chat`` if provided.
        """
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        kwargs: Dict[str, Any] = {"messages": messages, "temperature": 0.0}
        if response_format is not None:
            kwargs["response_format"] = response_format
        try:
            resp = self.client.chat(**kwargs)
        except Exception as exc:  # pragma: no cover - network failure
            logger.warning("LLMAdapter.complete: chat() failed (%s); returning empty answer", exc)
            return AnswerResult(text="")
        return _answer_from_response(resp)


# ---------------------------------------------------------------------------
# Response decoders
# ---------------------------------------------------------------------------


def _plan_from_response(resp: Any) -> PlanResult:
    if _is_track_a_chat_response(resp):
        tool_calls: List[Dict[str, Any]] = []
        for tc in (getattr(resp, "tool_calls", None) or []):
            try:
                name = getattr(tc, "name", None) or (tc.get("name") if isinstance(tc, dict) else "")
                args = getattr(tc, "arguments", None) or (tc.get("arguments") if isinstance(tc, dict) else {})
            except Exception:
                continue
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            if not isinstance(args, dict):
                args = {}
            tool_calls.append({"name": str(name or ""), "args": dict(args)})
        return PlanResult(
            tool_calls=tool_calls,
            content=str(getattr(resp, "content", "") or ""),
            raw=resp,
            prompt_tokens=int(getattr(resp, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(resp, "completion_tokens", 0) or 0),
        )
    # Generic dict-shape response.
    if isinstance(resp, dict):
        tc_list = resp.get("tool_calls") or []
        out = []
        for tc in tc_list:
            if not isinstance(tc, dict):
                continue
            args = tc.get("args") or tc.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            out.append({"name": str(tc.get("name") or ""), "args": dict(args or {})})
        return PlanResult(
            tool_calls=out,
            content=str(resp.get("content") or ""),
            raw=resp,
            prompt_tokens=int(resp.get("prompt_tokens", 0) or 0),
            completion_tokens=int(resp.get("completion_tokens", 0) or 0),
        )
    return PlanResult(tool_calls=[], content=str(resp or ""), raw=resp)


def _answer_from_response(resp: Any) -> AnswerResult:
    if _is_track_a_chat_response(resp):
        return AnswerResult(
            text=str(getattr(resp, "content", "") or ""),
            raw=resp,
            prompt_tokens=int(getattr(resp, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(resp, "completion_tokens", 0) or 0),
        )
    if isinstance(resp, dict):
        return AnswerResult(
            text=str(resp.get("text") or resp.get("content") or ""),
            raw=resp,
            prompt_tokens=int(resp.get("prompt_tokens", 0) or 0),
            completion_tokens=int(resp.get("completion_tokens", 0) or 0),
        )
    return AnswerResult(text=str(resp or ""), raw=resp)


__all__ = ["LLMAdapter", "PlanResult", "AnswerResult"]
