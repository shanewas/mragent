# Track B — Retrieval Loop, MCP Server, CLI, Adapters

Built the **Track B** half of MRAgent-OSS v0.1.

## Files (all under `/root/mragent/`)

| Path | Purpose | Status |
|---|---|---|
| `src/mragent/retrieve/__init__.py` | Module marker | written |
| `src/mragent/retrieve/types.py` | `RetrievedEvent`, `RetrievalResult` dataclasses | written |
| `src/mragent/retrieve/rerank.py` | `cosine_topk`, `llm_rerank_events` (with cosine fallback) | written |
| `src/mragent/retrieve/answer.py` | `synthesize_answer` with per-category formatting | written |
| `src/mragent/retrieve/tools.py` | All 7 tools as Python callables + `ToolBridge` dispatch | written |
| `src/mragent/retrieve/llm_adapter.py` | LLM adapter for the retrieval loop's tool-calling | written |
| `src/mragent/retrieve/loop.py` | `RetrievalLoop` with active reconstruction | written |
| `src/mragent/mcp_server.py` | MCP stdio server exposing 7 tools | written |
| `src/mragent/cli.py` | Click-based CLI: `init`, `ingest`, `query`, `serve`, `mcp`, `status`, `version` | written |
| `src/mragent/adapters/__init__.py` | Adapter package marker | written |
| `src/mragent/adapters/claude_code.py` | Claude Code wedge adapter (`get_install_snippet`, `get_one_liner`) | written |

## Notable design decisions

1. **`RetrievalLoop` is decoupled from `Memory`** — it takes a
   `graph`, `embeddings`, `llm`, and `token_counter` as constructor
   args so it can run on a graph from any source (SQLite, Postgres,
   remote API). The `Memory.query()` method delegates to it.
2. **Active reconstruction via seed-pool extension** — when the LLM
   calls `query_event_keywords`, the loop extends the seed pool with
   the returned cues. This is the mechanism by which `H^(t)`
   informs `Z^(t+1)` in the paper.
3. **Cosine rerank when match set > `RERANK_LIMIT=20`** — the loop
   defers to embedding similarity when `edges_by_tag` returns too
   many events; falls back to `llm_rerank_events` (with cosine
   fallback if the LLM fails to parse) to keep token cost low.
4. **MCP server lazy initialization** — `create_server()` boots
   cleanly without an `OPENAI_API_KEY` set. The first tool call
   triggers `_get_state()` which constructs the `Memory` instance;
   if the key is missing, that call returns an `isError=True`
   `CallToolResult` with a clear message. This makes the server
   safe to register in MCP clients even when the user hasn't set
   their env vars yet.
5. **CLI defaults to `deterministic` embeddings** — so `init`,
   `status`, and `version` work without any API key. Users opt into
   OpenAI embeddings with `--embeddings-backend openai`.
6. **One MCP server, ten host integrations** — the server speaks
   stdio JSON-RPC, so Claude Code, OpenCode, Cursor, Continue,
   Goose, Windsurf, VS Code, Gemini CLI, ChatGPT desktop, and
   Hermes (MCP-native) all light up the 7 tools with one
   `mragent mcp serve` process.

## Test coverage

30/30 pytest tests passing as of v0.1.0. See `tests/` for the suite:
`test_graph.py` (graph), `test_storage.py` (storage + factory),
`test_embeddings.py` (embedding backends), `test_api.py` (public API
+ SQLite persistence), `test_adapters.py` (Claude Code adapter),
`test_rerank.py` (cosine top-K), `test_answer.py` (synthesis),
`test_cli.py` (click subcommands), `test_mcp_server.py` (server boot).