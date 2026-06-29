"""
LLM client for MRAgent-OSS v0.1.

A thin wrapper around the OpenAI Python SDK's chat-completions endpoint.
Works for any OpenAI-compatible host by setting ``base_url``:

* OpenAI           — ``https://api.openai.com/v1``
* OpenRouter       — ``https://openrouter.ai/api/v1``  (Anthropic, Llama, …)
* Local vLLM/Ollama — ``http://localhost:8000/v1``

A single API key (env var) is consumed; default is ``OPENAI_API_KEY``.

The :class:`TokenCounter` aggregates prompt + completion tokens across calls
so the benchmark harness (Track C) and the public API can report cost.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Response types
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    """A single tool invocation request from the LLM."""

    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class ChatResponse:
    """Normalised response across all providers."""

    content: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    raw: Any = None

    @property
    def usage(self) -> Dict[str, int]:
        return {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens}


class TokenCounter:
    """Aggregates prompt + completion tokens across many chat() calls.

    Tracks a per-model breakdown so the benchmark harness can report
    cost per provider.
    """

    def __init__(self) -> None:
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.by_model: Dict[str, Dict[str, int]] = {}

    def add(self, model: str, prompt_tokens: int, completion_tokens: int) -> None:
        self.prompt_tokens += int(prompt_tokens or 0)
        self.completion_tokens += int(completion_tokens or 0)
        bucket = self.by_model.setdefault(model or "unknown", {"prompt": 0, "completion": 0})
        bucket["prompt"] += int(prompt_tokens or 0)
        bucket["completion"] += int(completion_tokens or 0)

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total,
            "by_model": dict(self.by_model),
        }


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class LLMClient:
    """OpenAI-compatible chat-completion client.

    Parameters
    ----------
    model:
        Model name (e.g. ``gpt-4o-mini``, ``anthropic/claude-3-haiku``, ``meta-llama/...``).
    api_key:
        API key. Falls back to ``OPENAI_API_KEY`` then ``MRAGENT_LLM_API_KEY``.
    base_url:
        Base URL. Falls back to ``OPENAI_BASE_URL`` env var.
    token_counter:
        Optional :class:`TokenCounter` to accumulate usage.
    """

    DEFAULT_MODEL = "gpt-4o-mini"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        token_counter: Optional[TokenCounter] = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("MRAGENT_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self.token_counter = token_counter or TokenCounter()
        self._client = None  # lazy

    def _get_client(self):  # pragma: no cover (network)
        if self._client is None:
            from openai import OpenAI
            kwargs: Dict[str, Any] = {}
            if self.api_key:
                kwargs["api_key"] = self.api_key
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = OpenAI(**kwargs)
        return self._client

    # ---- public API ----

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Any = "auto",
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        model: Optional[str] = None,
        response_format: Optional[Dict[str, str]] = None,
    ) -> ChatResponse:
        """Make a single chat completion call.

        ``messages`` is the standard ``[{"role": ..., "content": ...}, ...]`` list.
        ``tools`` is an OpenAI-style tool schema list.
        """
        client = self._get_client()
        use_model = model or self.model
        kwargs: Dict[str, Any] = {
            "model": use_model,
            "messages": list(messages),
            "temperature": float(temperature),
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = int(max_tokens)
        if tools:
            kwargs["tools"] = list(tools)
            kwargs["tool_choice"] = tool_choice
        if response_format is not None:
            kwargs["response_format"] = response_format

        resp = client.chat.completions.create(**kwargs)
        return self._normalise(resp, use_model)

    # ---- helpers ----

    def _normalise(self, resp: Any, model: str) -> ChatResponse:
        # OpenAI SDK returns ChatCompletion; index [0] is the choice.
        choice = resp.choices[0] if resp.choices else None
        content = ""
        tool_calls: List[ToolCall] = []
        if choice is not None:
            msg = choice.message
            content = (msg.content or "") if msg is not None else ""
            if msg is not None and getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    import json as _json
                    try:
                        args = _json.loads(tc.function.arguments or "{}")
                    except Exception:
                        args = {}
                    tool_calls.append(
                        ToolCall(id=tc.id, name=tc.function.name, arguments=args)
                    )
        usage = getattr(resp, "usage", None)
        pt = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
        ct = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
        self.token_counter.add(model, pt, ct)
        return ChatResponse(
            content=content,
            tool_calls=tool_calls,
            prompt_tokens=pt,
            completion_tokens=ct,
            model=model,
            raw=resp,
        )

    # ---- async-friendly entry point (placeholder for v0.2) ----

    async def achat(self, *args: Any, **kwargs: Any) -> ChatResponse:  # pragma: no cover
        """Async wrapper — currently a sync shim. Real async coming in v0.2."""
        return self.chat(*args, **kwargs)
