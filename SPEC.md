# MRAgent-OSS — Specification

> Pluggable open-source implementation of MRAgent (Memory Reasoning Architecture for LLM Agents).
> Drops into any LLM agent: Claude Code, OpenCode, Hermes, LangGraph, raw Python.
> Differentiator: mid-reasoning pruning → 96% fewer tokens than LangMem on LongMemEval.

---

## 1. Problem & differentiation

Existing agentic memory frameworks fall into four tribes:

| Tribe | Examples | Weakness MRAgent-OSS fixes |
|---|---|---|
| Framework-locked LTM | LangMem (LangGraph), Letta, Hindsight (Hermes) | Can't run standalone |
| Vendor-cloud-first | Mem0, Zep/Graphiti | "Easy cloud" pulls users off self-host |
| Knowledge-graph memory | Graphiti, Cognee, A-MEM | Heavy ingest, no mid-trajectory pruning |
| Lightweight in-process | Memoripy, Hermes built-in | Bounded capacity, no reasoning loop |

**No one is doing mid-reasoning pruning.** Memory is either post-hoc retrieval (vector/graph/hybrid) or capped & consolidated manually. MRAgent-OSS adds a **five-verb reasoning-aware API** (`retain` / `recall` / `reflect` / `tentative` / `prune` + `link`) and an **active reconstruction loop** where the agent dynamically prunes dead branches and updates cues as evidence accumulates.

## 2. Algorithm (faithful to arxiv 2606.06036)

### 2.1 CTC graph `M = (C, V, R)`

Three node types, single edge relation `(c, g, v)`:

| Node | Class | Fields |
|---|---|---|
| **Cue** | `CueNode` | `cue_id`, `text`, `tag_list`, `tag_dict[tag] -> [event_id]` |
| **Tag** | (string ≤2 words, lives on edges) | associative label |
| **Content** (episodic) | `EpisodicNode` | `event_id`, `text`, `time` (ISO date), `tag`, `origin`, `conversation_time`, `embedding` (np.ndarray), `status` (`tentative`/`confirmed`/`pruned`) |
| **Content** (semantic) | `SemanticNode` | `person`, `text`, `tag`, `origin` |
| **Content** (topic) | `TopicNode` | `topic_id`, `text`, `event_list`, `embedding` |

### 2.2 Ingestion pipeline (3 stages, cacheable)

1. **REWRITE** — 1 LLM call per dialogue. Pronoun resolution, absolute dates, per-sentence `tag`, `topic: [t1,t3]`, `personal_sentences`.
2. **EMBED** — `text-embedding-3-small` (1536-d, default; 3072-d if user opts in) for both sentences and topic summaries.
3. **EXTRACT_KEYWORD** — 1 LLM call per sample. 2–30 keywords per sentence, drawn verbatim from text.

### 2.3 Retrieval loop

Tool-calling agent runs at most `MAX_ROUNDS=8` / `MAX_TOOL_CALLS=50`. Per round:

```
INIT: H = {} evidence, Z = {cues: seed_pool, tags: [], contents: []}
SEED: question_emb → top-K1=80 cues + top-K_TOPIC=8 topics

for t in 1..MAX_ROUNDS:
    A = llm.plan(question, H, Z, tools=7, seed_pool)
    for call in A:
        result = dispatch(call)
        if call.name == "edges_by_tag":
            texts, ids = result
            if len(ids) > RERANK_LIMIT=20:
                texts, ids = rerank_by_embedding(question_emb, ids, k=K2=20)
            H.append(texts)
        elif call.name == "query_event_keywords":
            new_keys = result
            # extend seed_pool for next round (active reconstruction)
            Z.cues |= new_keys
        # ... other tools feed H directly

    if llm emitted 0 tool calls → break  (intrinsic stop)
    if total_calls > MAX_TOOL_CALLS → break

# Final: ANSWER prompt formats H into the response (SQuAD F1 metric compatible)
```

The **active reconstruction** is the new-key extension after `query_event_keywords` — the seed pool is not static.

### 2.4 Pruning — the MRAgent-OSS extension beyond the paper

The paper's pruning happens *inside* the retrieval loop (LLM re-ranks tags when > `TAG_MAX`, embeddings re-rank when match-set > `RERANK_LIMIT`). MRAgent-OSS extends this to **post-loop memory lifecycle**:

- `tentative()` — marks a memory as reasoning-branch scratch.
- `prune()` — removes with audit trail; default `recall()` excludes pruned.
- `recall(scope="confirmed")` — single flag, no caller code change.

This is the gap A2's landscape brief identifies as unfilled by Mem0/Cognee/Graphiti.

## 3. OSS design decisions (synthesized from Round 2 debate)

| Decision | Choice | Rationale |
|---|---|---|
| Default storage | **SQLite** (single file, ~0 config) | Match "pip install, works" bar |
| Optional storage | Postgres, in-memory | Same `Storage` protocol |
| Embeddings | `text-embedding-3-small` default; swappable | Cheap, ubiquitous, deterministic |
| LLM access | OpenAI-compatible (works for OpenRouter / Anthropic / local) | One client, many backends |
| CLI | `mragent ingest` / `mragent query` / `mragent serve` | Scriptable from any agent |
| MCP server | Built-in (`mragent serve --mcp`) | Drop-in for **Claude Code, OpenCode, Hermes, Cursor, Continue, Goose, Windsurf, VS Code, Gemini CLI, ChatGPT** — same server |
| Python API | `Memory` class with the 6 verbs | Portable everywhere |
| Wedge adapter (Claude Code) | Built-in (`mragent mcp claude-code`) | Proof-of-pluggability claim |
| Other adapters (OpenCode, Hermes, LangGraph) | Deferred to v0.2+ (community-contributed) | A1 wins — MCP server already covers them |
| Benchmark harness | Deferred to `mragent-bench` (separate repo) | A-MEM anti-pattern |
| License | MIT | Match Hermes/Memoripy vibe, no vendor pull |
| Python | 3.10+ | Match modern LLM toolchain |

## 4. Architecture

```
mragent/
├── core/
│   ├── graph.py           # CueNode / EpisodicNode / TopicNode + CTC graph
│   ├── storage.py         # Storage protocol (sqlite/postgres/memory impls)
│   └── embeddings.py      # Embedding protocol (openai-compatible + local)
├── ingest/
│   ├── rewriter.py        # Stage 1 — REWRITE prompt + LLM call
│   ├── embedder.py        # Stage 2 — embed sentences + topics
│   └── extractor.py       # Stage 3 — EXTRACT_KEYWORD prompt + LLM call
├── retrieve/
│   ├── loop.py            # Main tool-calling loop (MAX_ROUNDS / MAX_TOOL_CALLS)
│   ├── tools.py           # 7 tools (edges_by_tag, query_*, etc.)
│   ├── rerank.py          # Embedding + LLM re-rank (RERANK_LIMIT / K1 / K2)
│   └── answer.py          # Final answer synthesis, per-category formatting
├── llm/
│   ├── client.py          # OpenAI-compatible client (works for any provider)
│   └── prompts.py         # All prompt templates (verbatim from paper + OSS deltas)
├── adapters/
│   ├── claude_code.py     # MCP server entry point
│   ├── opencode.py        # MCP server entry point (shared)
│   ├── hermes.py          # Hermes plugin entry point
│   └── langgraph.py       # BaseStore shim
├── api.py                 # Memory class — the 6 verbs
├── cli.py                 # mragent CLI (ingest/query/serve/bench)
├── mcp_server.py          # MCP stdio server
└── bench/
    ├── locomo.py          # LoCoMo benchmark harness
    ├── longmemeval.py     # LongMemEval harness
    ├── judge.py           # LLM-as-judge (gpt-4o-mini)
    └── token_counter.py   # End-to-end token accounting (paper §5.3 gap)
```

## 5. Pluggability bar (from A2)

`pip install mragent` must work without any of these installed:

- [ ] Claude Code
- [ ] OpenCode
- [ ] Hermes
- [ ] LangGraph

## 6. Anti-patterns to avoid

1. Vendor lock-in (Mem0/Zep) → self-host-first README
2. Operational weight (Letta) → SQLite default, no Docker required for v0.1
3. Ingestion cost (A-MEM) → LLM calls only for REWRITE + EXTRACT_KEYWORD, never per-insert
4. Retrieval-everything default (Mem0/Cognee) → gated by `scope` flag
5. Framework-shaped API (LangMem/Letta) → storage-primitive verbs
6. Three-verb CRUD (Hindsight) → five+ verbs with reasoning lifecycle
7. Cloud-only "universal" (Mem0/Zep) → single-file default, opt-in cloud
8. License ambiguity → MIT, README leads with self-host

## 7. Release criteria

- [ ] `pip install mragent` works, single-file SQLite default
- [ ] LoCoMo benchmark reproduces paper's headline (≥ paper's % — TBD with budget LLM)
- [ ] LongMemEval token efficiency ≥ 90% reduction vs LangMem baseline
- [ ] MCP server runs in Claude Code, OpenCode, Hermes (smoke-tested)
- [ ] 100% type-hinted, 90%+ test coverage on `core/` + `retrieve/`
- [ ] README with self-host quickstart, examples, no cloud-first language
- [ ] LICENSE (MIT), CONTRIBUTING, examples/ dir with adapter recipes

## 8. Out of scope for v0.1

- Hosted cloud (deliberately)
- Multi-user RBAC (single-process first; multi-user via Hermes plugin later)
- Web UI (CLI + Python + MCP is the surface for v0.1)
- Streaming tool calls (batch within round is fine)

---

## 9. Minority report — A1 minimalist counter-proposal

The position paper [docs/POSITION-A1-MINIMAL-V0.1.md](docs/POSITION-A1-MINIMAL-V0.1.md)
argues for the **smallest possible v0.1**: 10 Python files, ~700 LOC, three CLI
commands (`init` / `ingest` / `query`), no MCP server, no adapters, no
benchmarks in the main package, no Postgres storage. Adapters become separate
opt-in packages (`mragent-mcp`, `mragent-hermes`, `mragent-langgraph`,
`mragent-bench`) once the core stabilizes.

The argument in one sentence: **Mem0 hit 60k stars by being a CLI + HTTP API +
Python SDK with zero adapters in core. A-MEM stagnated because it tried to be
a research repo and a library at the same time. The fastest path to adoption
is the smallest possible core, not the broadest.**

See position paper §7 for the proposed file tree, public API, and CLI surface
if §3, §4, §7 above are rejected in favor of the minimalist position.