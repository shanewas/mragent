# Track A — Core, Storage, Ingestion, Public API

Built the **Track A** half of MRAgent-OSS v0.1.

## Files (all under `/root/mragent/`)

| Path | Purpose | Status |
|---|---|---|
| `pyproject.toml` | MIT, Python 3.10+, deps + extras | written |
| `src/mragent/_version.py` | `__version__ = "0.1.0"` | written |
| `src/mragent/__init__.py` | Public exports (`Memory`, `MemoryConfig`, `MemoryHit`) | written |
| `src/mragent/core/__init__.py` | Re-exports graph, storage, embeddings types | written |
| `src/mragent/core/graph.py` | `CueNode`, `EpisodicNode`, `SemanticNode`, `TopicNode`, `Link`, `MemoryStatus`, `MemoryGraph` | written |
| `src/mragent/core/storage.py` | `Storage` ABC + `SQLiteStorage` + `MemoryStorage` + factory | written |
| `src/mragent/core/embeddings.py` | `Embeddings` ABC + `OpenAI` + `Local` + `Deterministic` | written |
| `src/mragent/llm/client.py` | OpenAI-compatible `LLMClient` + `TokenCounter` | written |
| `src/mragent/llm/prompts.py` | All 5 verbatim prompts | written |
| `src/mragent/ingest/pipeline.py` | `IngestionPipeline` with per-stage file cache | written |
| `src/mragent/ingest/rewriter.py` | REWRITE prompt + JSON parser + ID validation | written |
| `src/mragent/ingest/extractor.py` | EXTRACT_KEYWORD prompt + verbatim-text enforcement | written |
| `src/mragent/ingest/jsonl.py` | `iter_jsonl()` for LoCoMo / LongMemEval inputs | written |
| `src/mragent/api.py` | `MemoryConfig` + `Memory` class with the 6 verbs + `ingest()` | written |

## Notable design decisions

1. **Pydantic models in graph indexes** — `MemoryGraph.episode_events`
   stores `EpisodicNode` instances (not raw dicts) so callers can use
   attribute access. The storage layer uses a `_gv()` helper that
   handles both Pydantic and dict shapes so the JSON round-trip is
   loss-free.
2. **Numpy embeddings serialised as base64-tagged dicts** — pydantic v2
   cannot serialize `np.ndarray` directly. `_NodeBase.to_dict()`
   encodes embeddings as `{"__ndarray__": True, "data_b64": "...",
   "shape": [...]}` and `from_dict()` decodes them back.
3. **`Storage` ABC + two impls** — SQLite (default, single file) and
   Memory (in-process dict). Factory `make_storage()` accepts either
   a `StorageConfig` or a raw `db_path` string for ergonomics.
4. **Lazy LLM construction** — `Memory` only constructs an
   `LLMClient` when a method that needs it is called, so
   `Memory(retain_only=True)` is feasible (CLI `init`/`status`).
5. **`DeterministicEmbeddings` backend** — hash-based 64-d vectors.
   The CLI defaults to this so `init`/`status` work without an
   OpenAI key. Real callers override with `--embeddings-backend openai`.