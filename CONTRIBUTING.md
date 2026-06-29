# Contributing

Thanks for considering a contribution to MRAgent-OSS. This is a research-
adjacent OSS project; the goal is to stay small, focused, and easy to read.

## Dev setup

```bash
git clone https://github.com/mragent-oss/mragent
cd mragent
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,local]"
pytest tests/ -v
```

## Where to start

| Area | Files | Notes |
|---|---|---|
| CTC graph | `src/mragent/core/graph.py` | Pydantic models, indexes |
| Storage | `src/mragent/core/storage.py` | SQLite + in-memory impls |
| Public API | `src/mragent/api.py` | The 6 verbs |
| Retrieval | `src/mragent/retrieve/` | The active-reconstruction loop |
| MCP server | `src/mragent/mcp_server.py` | Stdio JSON-RPC |
| CLI | `src/mragent/cli.py` | Click subcommands |
| Adapters | `src/mragent/adapters/` | One per host framework |

## Adding a new adapter

An adapter is a print-ready install recipe plus (optionally) a small
glue module. The pattern (see `adapters/claude_code.py`):

1. Provide `get_install_snippet()` returning the JSON config snippet
   for `.mcp.json`.
2. Provide `get_one_liner()` returning the shell command for the
   host's own MCP install (e.g. `claude mcp add`).
3. If the host exposes native tool-call hooks (Hermes plugin entry,
   LangGraph BaseStore shim), add a thin wrapper that calls the
   `Memory` API. Don't import the MCP server from here — it's a
   transport, not a host integration.

## Adding a new storage backend

Implement the `Storage` ABC in `core/storage.py`:

```python
class PostgresStorage(Storage):
    def __init__(self, dsn: str) -> None: ...
    def save_graph(self, graph: MemoryGraph) -> None: ...
    def load_graph(self) -> MemoryGraph: ...
    def add_event(self, event: Any) -> None: ...
    def prune_event(self, event_id: str, reason: str = "") -> None: ...
    def list_events(self, status=None, limit=1000) -> list: ...
```

Add a branch to `make_storage()`. Add a test in `tests/test_storage.py`.

## Adding a new LLM provider

The `LLMClient` in `llm/client.py` is OpenAI-compatible. If the new
provider speaks the same protocol, just point `OPENAI_BASE_URL` at it.
If it doesn't, subclass `LLMClient` and override `chat()`.

## Pull request checklist

- [ ] Tests pass: `pytest tests/ -v`
- [ ] No new lint errors
- [ ] Type hints on every public function
- [ ] Commit message explains *why*, not just *what*
- [ ] At least one test for any new behavior

## Release process

We follow semver. v0.x.y is pre-1.0; minor bumps can include breaking
changes but each is called out in `RELEASE_NOTES.md`.

To cut a release:

1. Bump `__version__` in `src/mragent/_version.py`.
2. Update `RELEASE_NOTES.md` with the diff.
3. Tag: `git tag -a v0.X.Y -m "..."`
4. Push: `git push origin main --tags`