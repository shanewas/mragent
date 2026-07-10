# Release Notes — v0.1.0 (2026-06-29)

First public release of MRAgent-OSS, the open-source implementation of
MRAgent (arXiv:2606.06036).

## What's in this release

- **CTC graph core** (`mragent_oss.core.graph`) — `CueNode`, `EpisodicNode`,
  `SemanticNode`, `TopicNode`, `Link`, plus the `MemoryGraph` wrapper
  with all index dicts (`keys`, `episode_events`, `episode_links`,
  `key_to_values`, `event_to_keys`, `by_tag`, `by_key`, `tag_list`,
  `topic_dict`, `persona_list`, `topic_embeddings`).
- **Three-verb + 3 verb lifecycle API** (`mragent_oss.api.Memory`):
  `retain`, `recall`, `reflect`, `tentative`, `prune`, `promote`, `link`.
- **Storage protocol** with two impls: `SQLiteStorage` (default, single
  file at `~/.mragent/store.db` or `$MRAGENT_DB_PATH`) and
  `MemoryStorage` (in-process dict).
- **Embeddings protocol** with three backends: `OpenAIEmbeddings`,
  `LocalEmbeddings` (sentence-transformers, optional), and a
  `DeterministicEmbeddings` (test/CLI bootstrap).
- **LLM client** (`mragent_oss.llm.client`) — OpenAI-compatible, works for
  OpenRouter, Anthropic via OpenRouter, and local vLLM.
- **Three-stage ingestion pipeline** (REWRITE → EMBED → EXTRACT_KEYWORD)
  with per-stage file cache.
- **Retrieval loop** (`mragent_oss.retrieve.loop`) — the active
  reconstruction loop with seed-pool extension on `query_event_keywords`
  and embedding rerank on `edges_by_tag` when match set > `RERANK_LIMIT=20`.
- **Seven tools** (`mragent_oss.retrieve.tools`): `edges_by_tag`,
  `query_conversation_time`, `query_event_keywords`, `query_event_context`,
  `query_personal_information`, `query_personal_aspect`, `query_topic_events`.
- **MCP stdio server** (`mragent_oss.mcp_server`) — exposes the 7 tools and
  the 6 `Memory` verbs to any MCP-capable host: Claude Code, OpenCode,
  Cursor, Continue, Goose, Windsurf, VS Code, Gemini CLI, ChatGPT desktop.
- **CLI** (`mragent_oss.cli`): `init`, `ingest`, `query`, `serve`,
  `mcp serve`, `mcp claude-code`, `status`, `version`.
- **HTTP server** (`mragent serve`) — FastAPI on port 8765 with
  `/health`, `/v1/retain`, `/v1/recall`, `/v1/reflect`, `/v1/query`.
- **Claude Code wedge adapter** (`mragent_oss.adapters.claude_code`) —
  prints the exact install recipe + JSON snippet for `.mcp.json`.
- **Verbatim prompts** for REWRITE, EXTRACT_KEYWORD, EVENT_KEYWORDS,
  ANSWER_SORT, TOOL_CALL — all faithful to arxiv:2606.06036.

## Install

```bash
pip install -e ".[dev]"
```

For local embeddings (avoids OpenAI dependency):
```bash
pip install -e ".[local,dev]"
```

## Quickstart

```bash
mragent init                                     # create ~/.mragent/store.db
mragent ingest path/to/dialogues.jsonl           # populate the CTC graph
mragent query "what did Nate win?"               # ask a question
mragent mcp claude-code                          # print Claude Code install recipe
```

Or in Python:

```python
from mragent_oss import Memory, MemoryConfig

m = Memory(MemoryConfig(db_path="~/.mragent/store.db"))
mid = m.retain("Nate won a goldfish at the fair.")
hits = m.recall("What did Nate win?", k=5)
for h in hits:
    print(h.memory_id, h.text, h.score)
```

## Plug into Claude Code in 30 seconds

```bash
claude mcp add mragent --transport stdio \
  --command "mragent" --args "mcp serve" \
  --env OPENAI_API_KEY="$OPENAI_API_KEY"
```

Restart Claude Code — the 7 mragent tools will appear in the tool list.

## Out of scope (deferred)

- Postgres storage backend (v0.3)
- OpenCode / Hermes / LangGraph native adapters (community-contributed, v0.2+)
- Benchmark harness (separate `mragent-bench` repo, v0.2)
- Hosted cloud (intentionally not planned)

See `SPEC.md` for the full design rationale and
`docs/argument_full_platform.md` / `docs/POSITION-A1-MINIMAL-V0.1.md`
for the architecture debate that shaped this release.