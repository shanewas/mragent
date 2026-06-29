# mragent

**Pluggable open-source agentic memory layer. 96% fewer tokens than LangMem.**

Implements MRAgent (NUS, arXiv:2606.06036) — the Cue-Tag-Content graph + mid-reasoning
pruning loop that the paper benchmarks at 118K vs 3.26M tokens vs LangMem on LongMemEval.

```bash
pip install mragent
mragent init               # creates ~/.mragent/store.db
mragent ingest file.jsonl  # populates the CTC graph
mragent query "what did Nate win?"   # runs the retrieval loop
```

Works with **Claude Code, OpenCode, Hermes, LangGraph** via MCP server or Python adapter.

## Why MRAgent-OSS

| Framework | Limitation |
|---|---|
| LangMem | LangGraph-only |
| Mem0 | Vendor pull, "easy cloud" |
| Letta | Full runtime, operational weight |
| A-MEM | Per-insert LLM call, stale |
| Graphiti / Cognee | Heavy ingest, no mid-trajectory pruning |
| Hindsight | Hermes-only |

**MRAgent-OSS is the first memory layer where the agent itself decides mid-trajectory
which reasoning branch to drop, while still giving you a single-file SQLite default.**

See [SPEC.md](SPEC.md) for the algorithm and design rationale.

## Status

v0.1 — see [RELEASE_NOTES.md](RELEASE_NOTES.md).