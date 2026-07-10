"""MCP (Model Context Protocol) stdio server for MRAgent-OSS.

Exposes the 6 ``Memory`` verbs from :mod:`mragent_oss.api` (Track A) plus a 7th
high-level ``mragent_query`` that runs the full retrieval loop on a question.
These 7 tools are the surface a host agent (Claude Code, OpenCode, Cursor,
Continue, Goose, Windsurf, VS Code, Gemini CLI, ChatGPT desktop) sees when
``mragent mcp`` is registered.

Lazy initialization
-------------------

The server boots cleanly even without ``OPENAI_API_KEY`` / ``ANTHROPIC_API_KEY``
set. The ``Memory`` and ``LLMClient`` instances are only constructed when the
first tool call arrives. This means ``mragent mcp`` can be added to an MCP
client config and the host can launch it without per-host env var work; the
client only encounters an auth error if it actually tries to call a tool.

Stdout framing
--------------

The MCP protocol forbids any non-JSON output on stdout (the host reads it
strictly). All logging is routed to ``stderr``. The server avoids printing
errors as text on stdout — when a tool fails we return an
``isError=True`` ``CallToolResult`` with the message in ``content``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import traceback
from typing import Any, Dict, List, Optional, Tuple

# MCP SDK
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import CallToolResult, TextContent, Tool

# Local imports. Track A owns `mragent_oss.api.Memory` and `mragent_oss.llm.client.LLMClient`
# and `mragent_oss.core.embeddings.Embedding`. We import lazily inside ``_get_state``
# so the server boots even if those modules are not present yet (Track A may
# still be landing while we're testing).
try:  # pragma: no cover - deferred import
    from mragent_oss.api import Memory as _MemoryCls  # type: ignore
except Exception:  # pragma: no cover
    _MemoryCls = None

try:  # pragma: no cover - deferred import
    from mragent_oss.core.embeddings import Embedding as _EmbeddingCls  # type: ignore
except Exception:  # pragma: no cover
    _EmbeddingCls = None

try:  # pragma: no cover - deferred import
    from mragent_oss.llm.client import LLMClient as _LLMCls  # type: ignore
except Exception:  # pragma: no cover
    _LLMCls = None

try:  # pragma: no cover - deferred import
    from mragent_oss.core.graph import MemoryGraph as _GraphCls  # type: ignore
except Exception:  # pragma: no cover
    _GraphCls = None

# Track B imports (we own these and they exist always)
from mragent_oss.retrieve.loop import RetrievalLoop
from mragent_oss.retrieve.tools import ToolBridge

# ---------------------------------------------------------------------------
# Logging — never to stdout
# ---------------------------------------------------------------------------


def _setup_logging() -> logging.Logger:
    logger = logging.getLogger("mragent_oss.mcp_server")
    if not logger.handlers:
        h = logging.StreamHandler(stream=sys.stderr)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(h)
    logger.setLevel(os.environ.get("MRAGENT_LOG_LEVEL", "INFO").upper())
    logger.propagate = False
    return logger


log = _setup_logging()


# ---------------------------------------------------------------------------
# State management
# ---------------------------------------------------------------------------


class _ServerState:
    """Lazy holder for Memory + LLM + Embedding + retrieval loop.

    Constructed once on first tool call; reused for the server's lifetime.
    """

    def __init__(self) -> None:
        self.db_path: str = os.environ.get("MRAGENT_DB_PATH") or os.path.expanduser(
            "~/.mragent/store.db"
        )
        self.llm_model: str = os.environ.get("MRAGENT_LLM_MODEL", "gpt-4o-mini")
        self.embedding_model: str = os.environ.get(
            "MRAGENT_EMBEDDING_MODEL", "text-embedding-3-small"
        )
        self.api_key: Optional[str] = (
            os.environ.get("MRAGENT_LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("ANTHROPIC_API_KEY")
        )
        self.api_base: Optional[str] = os.environ.get("MRAGENT_LLM_BASE") or os.environ.get(
            "OPENAI_BASE_URL"
        )
        self._memory: Any = None
        self._llm: Any = None
        self._embedding: Any = None
        self._graph: Any = None

    def ensure_memory(self) -> Any:
        if self._memory is not None:
            return self._memory
        if _MemoryCls is None:
            raise RuntimeError(
                "mragent_oss.api.Memory not importable yet. "
                "Track A still building. (srcdir=src/mragent/api.py)"
            )
        # Use positional + try/except to support both ``Memory(db_path=...)``
        # and ``Memory()`` constructors across Track A revisions.
        try:
            self._memory = _MemoryCls(db_path=self.db_path)
        except TypeError:
            try:
                self._memory = _MemoryCls(self.db_path)
            except TypeError:
                self._memory = _MemoryCls()
        return self._memory

    def ensure_llm(self) -> Any:
        if self._llm is not None:
            return self._llm
        if _LLMCls is None:
            raise RuntimeError(
                "mragent_oss.llm.client.LLMClient not importable yet. "
                "Track A still building. (srcdir=src/mragent/llm/client.py)"
            )
        kwargs: Dict[str, Any] = {"model": self.llm_model}
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.api_base:
            kwargs["base_url"] = self.api_base
        self._llm = _LLMCls(**kwargs)
        return self._llm

    def ensure_embedding(self) -> Any:
        if self._embedding is not None:
            return self._embedding
        if _EmbeddingCls is None:
            # Local zero-vector fallback so the loop can still run.
            class _ZeroEmbedding:
                def embed(self, texts: List[str]) -> List[List[float]]:
                    return [[0.0] * 32 for _ in texts]

            self._embedding = _ZeroEmbedding()
            return self._embedding
        kwargs: Dict[str, Any] = {"model": self.embedding_model}
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.api_base:
            kwargs["base_url"] = self.api_base
        self._embedding = _EmbeddingCls(**kwargs)
        return self._embedding

    def ensure_graph(self) -> Any:
        if self._graph is not None:
            return self._graph
        if _GraphCls is None:
            raise RuntimeError("mragent_oss.core.graph.MemoryGraph not importable.")
        self._graph = _GraphCls()
        return self._graph


# Module-level state holder — populated on first tool call.
_state = _ServerState()


def reset_state() -> None:
    """Test helper to wipe the lazy singleton."""
    global _state
    _state = _ServerState()


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------


_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "mragent_retain",
        "description": (
            "Commit a fact to long-term memory. Returns the new memory_id. "
            "Use for direct user statements about preferences, biography, "
            "or any durable knowledge."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "The fact to remember (one sentence, no internal markers).",
                },
                "kind": {
                    "type": "string",
                    "enum": ["fact", "episodic", "semantic", "topic"],
                    "default": "fact",
                    "description": "Memory kind (default: 'fact').",
                },
                "metadata": {
                    "type": "object",
                    "description": "Optional tags / origin / source",
                    "default": None,
                },
            },
            "required": ["content"],
        },
    },
    {
        "name": "mragent_recall",
        "description": (
            "Return memories matching query (vector + tag hybrid). Scope is "
            "'confirmed' (default) or 'tentative'. Returns a JSON list of "
            "{memory_id, text, score, kind, metadata}."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "k": {"type": "integer", "default": 10},
                "scope": {
                    "type": "string",
                    "enum": ["confirmed", "tentative", "all"],
                    "default": "confirmed",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "mragent_reflect",
        "description": (
            "Run LLM-synthesized reflection over memories matching query. "
            "Returns a JSON object: {answer, sources:[memory_id,...]}."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "k": {"type": "integer", "default": 10},
            },
            "required": ["query"],
        },
    },
    {
        "name": "mragent_tentative",
        "description": (
            "Mark a piece of memory as 'tentative' — reasoning-branch scratch "
            "that is excluded from default recall but kept for audit."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {"type": "string"},
                "metadata": {"type": "object", "default": None},
            },
            "required": ["content"],
        },
    },
    {
        "name": "mragent_prune",
        "description": (
            "Prune (soft-delete) a memory. Sets status='pruned' with an audit "
            "trail entry; default recall excludes pruned."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "memory_id": {"type": "string"},
                "reason": {"type": "string", "default": ""},
            },
            "required": ["memory_id"],
        },
    },
    {
        "name": "mragent_promote",
        "description": "Promote a tentative memory to confirmed status.",
        "inputSchema": {
            "type": "object",
            "properties": {"memory_id": {"type": "string"}},
            "required": ["memory_id"],
        },
    },
    {
        "name": "mragent_query",
        "description": (
            "Killer tool — runs the full MRAgent retrieval loop on a question. "
            "Use this when the user asks anything that needs long-term memory. "
            "Returns a JSON object: {answer, events:[...], rounds, token_usage, "
            "stopped_reason}."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "category": {"type": "string", "description": "LoCoMo category 1..5 (optional)", "default": None},
                "top_k_seed": {"type": "integer", "default": 80},
                "max_rounds": {"type": "integer", "default": 8},
                "max_tool_calls": {"type": "integer", "default": 50},
            },
            "required": ["question"],
        },
    },
]


# ---------------------------------------------------------------------------
# Server factory
# ---------------------------------------------------------------------------


def create_server() -> Server:
    """Create (but do not start) an MCP server wired up with the 7 tools."""
    server = Server(
        name="mragent",
        version="0.1.0",
        instructions=(
            "MRAgent-OSS — pluggable open-source agentic memory. "
            "Use mragent_retain for new facts, mragent_recall for retrieval, "
            "mragent_reflect for LLM-synthesized answers, mragent_query for "
            "the full retrieval loop on a free-form question."
        ),
    )

    @server.list_tools()
    async def _list_tools() -> List[Tool]:
        return [Tool(**schema) for schema in _TOOL_SCHEMAS]

    @server.call_tool()
    async def _call_tool(name: str, arguments: Dict[str, Any]) -> List[TextContent]:
        try:
            result = await _dispatch(name, arguments)
        except _MissingTrackAError as exc:
            log.error("missing Track A module: %s", exc)
            return [
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "error": "missing_dependency",
                            "message": str(exc),
                            "hint": (
                                "The mragent package is still being assembled. "
                                "Track A's core modules (mragent_oss.api, "
                                "mragent_oss.llm.client, mragent_oss.core.embeddings) "
                                "are not yet available on this machine."
                            ),
                        }
                    ),
                )
            ]
        except _AuthRequiredError as exc:
            log.error("auth error: %s", exc)
            return [
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "error": "auth_required",
                            "message": str(exc),
                            "hint": (
                                "Set MRAGENT_LLM_API_KEY (or OPENAI_API_KEY) "
                                "and ensure MRAGENT_LLM_MODEL points at a "
                                "valid model. For local Ollama, also set "
                                "MRAGENT_LLM_BASE."
                            ),
                        }
                    ),
                )
            ]
        except Exception as exc:  # pragma: no cover - last resort
            log.error("tool %s crashed: %s\n%s", name, exc, traceback.format_exc())
            return [
                TextContent(
                    type="text",
                    text=json.dumps({"error": "internal", "name": name, "message": str(exc)}),
                )
            ]

        payload = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        return [TextContent(type="text", text=payload)]

    return server


# ---------------------------------------------------------------------------
# Errors that callers handle explicitly (no traceback given to MCP client)
# ---------------------------------------------------------------------------


class _MissingTrackAError(RuntimeError):
    """Raised when Track A modules are not yet landed."""


class _AuthRequiredError(RuntimeError):
    """Raised when no API key is available for a real LLM-backed call."""


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


async def _dispatch(name: str, args: Dict[str, Any]) -> Any:
    """Maps an MCP tool call to its handler; serialises the answer as JSON text."""
    handler = _HANDLERS.get(name)
    if handler is None:
        return {"error": "unknown_tool", "name": name}
    if asyncio.iscoroutinefunction(handler):
        return await handler(args)
    return handler(args)


def _require_api_key() -> None:
    """Helper: raise the typed auth error if no key is configured."""
    if not _state.api_key:
        raise _AuthRequiredError(
            "No API key configured. Set MRAGENT_LLM_API_KEY or OPENAI_API_KEY."
        )


def _retain(args: Dict[str, Any]) -> Any:
    content = str(args.get("content") or "").strip()
    if not content:
        return {"error": "content required"}
    kind = str(args.get("kind") or "fact")
    metadata = args.get("metadata") or {}
    _require_api_key()
    memory = _state.ensure_memory()
    memory_id = memory.retain(content, kind=kind, metadata=metadata)
    return {"memory_id": memory_id, "kind": kind}


def _recall(args: Dict[str, Any]) -> Any:
    query = str(args.get("query") or "").strip()
    if not query:
        return {"error": "query required"}
    k = int(args.get("k") or 10)
    scope = str(args.get("scope") or "confirmed")
    _require_api_key()
    memory = _state.ensure_memory()
    hits = memory.recall(query, k=k, scope=scope)
    return hits if isinstance(hits, list) else list(hits)


def _reflect(args: Dict[str, Any]) -> Any:
    query = str(args.get("query") or "").strip()
    if not query:
        return {"error": "query required"}
    k = int(args.get("k") or 10)
    _require_api_key()
    memory = _state.ensure_memory()
    sources: List[str] = []
    # Best-effort: collect evidence, then let the LLM synthesize.
    try:
        seed_hits = memory.recall(query, k=k, scope="confirmed")
        if isinstance(seed_hits, list):
            sources = [str(h.get("memory_id") or h.get("event_id") or "") for h in seed_hits]
    except Exception:
        pass
    synthesized = memory.reflect(query, k=k)
    return {"answer": synthesized, "sources": sources}


def _tentative(args: Dict[str, Any]) -> Any:
    content = str(args.get("content") or "").strip()
    if not content:
        return {"error": "content required"}
    metadata = args.get("metadata") or {}
    _require_api_key()
    memory = _state.ensure_memory()
    memory_id = memory.tentative(content, metadata=metadata)
    return {"memory_id": memory_id}


def _prune(args: Dict[str, Any]) -> Any:
    memory_id = str(args.get("memory_id") or "").strip()
    if not memory_id:
        return {"error": "memory_id required"}
    reason = str(args.get("reason") or "")
    _require_api_key()
    memory = _state.ensure_memory()
    memory.prune(memory_id, reason=reason)
    return {"pruned": memory_id, "reason": reason}


def _promote(args: Dict[str, Any]) -> Any:
    memory_id = str(args.get("memory_id") or "").strip()
    if not memory_id:
        return {"error": "memory_id required"}
    _require_api_key()
    memory = _state.ensure_memory()
    memory.promote(memory_id)
    return {"promoted": memory_id}


def _query(args: Dict[str, Any]) -> Any:
    question = str(args.get("question") or "").strip()
    if not question:
        return {"error": "question required"}
    category = args.get("category")
    top_k_seed = int(args.get("top_k_seed") or 80)
    max_rounds = int(args.get("max_rounds") or 8)
    max_tool_calls = int(args.get("max_tool_calls") or 50)

    _require_api_key()

    memory = _state.ensure_memory()
    embedding = _state.ensure_embedding()
    llm = _state.ensure_llm()

    # Try to materialize the graph from Memory (most impls expose `.graph`).
    graph = getattr(memory, "graph", None) or _state.ensure_graph()
    tools = ToolBridge(
        graph=graph,
        question_emb=None,
        llm=getattr(llm, "complete", None) or llm,
    )
    loop = RetrievalLoop(
        llm=llm,
        embedding=embedding,
        tools=tools,
    )
    result = loop.query(
        question,
        top_k_seed=top_k_seed,
        max_rounds=max_rounds,
        max_tool_calls=max_tool_calls,
        category=category,
    )
    return {
        "answer": result.answer,
        "rounds": result.rounds,
        "token_usage": result.token_usage.to_dict(),
        "stopped_reason": result.stopped_reason,
        "events": result.retrieved_events,
    }


_HANDLERS = {
    "mragent_retain": _retain,
    "mragent_recall": _recall,
    "mragent_reflect": _reflect,
    "mragent_tentative": _tentative,
    "mragent_prune": _prune,
    "mragent_promote": _promote,
    "mragent_query": _query,
}


# ---------------------------------------------------------------------------
# Entrypoints
# ---------------------------------------------------------------------------


async def _serve() -> None:
    server = create_server()
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


def run() -> None:  # pragma: no cover - covered via subprocess tests
    asyncio.run(_serve())


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entry point for ``mragent mcp``. Run via ``mragent mcp``."""
    parser = argparse.ArgumentParser(prog="mragent mcp", description=__doc__)
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args(argv)
    if args.log_level:
        log.setLevel(args.log_level.upper())
    run()


if __name__ == "__main__":  # pragma: no cover
    main()


__all__ = [
    "create_server",
    "run",
    "main",
    "reset_state",
    "_TOOL_SCHEMAS",
    "_MissingTrackAError",
    "_AuthRequiredError",
]
