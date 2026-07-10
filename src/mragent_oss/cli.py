"""Command-line interface for MRAgent-OSS.

Subcommands
-----------

``mragent init``
    Create the default ``~/.mragent/store.db`` (or whatever ``--db-path``
    points at) and print the location.

``mragent ingest <path>``
    Batch-ingest a JSONL file (LoCoMo / LongMemEval compatible) into the
    CTC graph via the three-stage ingestion pipeline.

``mragent query "<question>"``
    Run the full retrieval loop on a question and print the answer plus
    token usage and retrieved event count.

``mragent serve``
    Start a FastAPI HTTP server with ``/health``, ``/v1/retain``,
    ``/v1/recall``, ``/v1/query``, ``/v1/reflect``.

``mragent mcp``
    Start the MCP stdio server (Claude Code, OpenCode, Cursor, etc.).
    ``mragent mcp claude-code`` prints the exact install recipe.

``mragent status``
    Print database statistics.

``mragent version``
    Print ``__version__``.

Every subcommand honours ``--db-path``, ``--llm-model``,
``--embedding-model``, ``--embeddings-backend`` (``openai``/``local``/
``deterministic``) and ``--llm-api-key-env``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, Optional

import click

from ._version import __version__


def _build_memory(ctx):
    """Construct a Memory from the click context."""
    from .api import Memory, MemoryConfig

    kwargs: Dict[str, Any] = {
        "db_path": ctx.obj["db_path"],
        "embeddings_backend": ctx.obj["embeddings_backend"],
        "llm_api_key_env": ctx.obj["llm_api_key_env"],
    }
    if ctx.obj["llm_model"]:
        kwargs["llm_model"] = ctx.obj["llm_model"]
    if ctx.obj["embedding_model"]:
        kwargs["embeddings_model"] = ctx.obj["embedding_model"]
    api_key = os.environ.get(ctx.obj["llm_api_key_env"])
    if api_key:
        kwargs["llm_api_key"] = api_key
    cfg = MemoryConfig(**kwargs)
    return Memory(cfg)


@click.group()
@click.option("--db-path", default=None, help="Path to the SQLite store (default: ~/.mragent/store.db)")
@click.option("--llm-model", default=None, help="LLM model name (e.g. google/gemini-2.5-flash via OpenRouter)")
@click.option("--embedding-model", default=None, help="Embedding model name")
@click.option(
    "--embeddings-backend",
    default="deterministic",
    type=click.Choice(["deterministic", "openai", "local"]),
    help="Embeddings backend (deterministic is the no-cost default for tests/CLI bootstrap)",
)
@click.option("--llm-api-key-env", default="OPENAI_API_KEY", help="Environment variable name holding the LLM API key")
@click.pass_context
def cli(ctx, db_path, llm_model, embedding_model, embeddings_backend, llm_api_key_env):
    """mragent — pluggable open-source agentic memory layer."""
    ctx.ensure_object(dict)
    ctx.obj["db_path"] = db_path
    ctx.obj["llm_model"] = llm_model
    ctx.obj["embedding_model"] = embedding_model
    ctx.obj["embeddings_backend"] = embeddings_backend
    ctx.obj["llm_api_key_env"] = llm_api_key_env


@cli.command()
@click.pass_context
def init(ctx):
    """Create the SQLite store and print its location."""
    db = ctx.obj["db_path"] or os.path.expanduser("~/.mragent/store.db")
    parent = os.path.dirname(db) or "."
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    # Touch a Memory instance — this creates the file + schema.
    m = _build_memory(ctx)
    m.stats()  # warm the in-memory graph
    click.echo(db)


@cli.command()
@click.argument("path", type=click.Path(exists=True))
@click.pass_context
def ingest(ctx, path):
    """Batch-ingest a JSONL file into the CTC graph."""
    m = _build_memory(ctx)
    t0 = time.time()
    result = m.ingest(path)
    elapsed = time.time() - t0
    click.echo(json.dumps({**result, "elapsed_s": round(elapsed, 2)}, indent=2))


@cli.command()
@click.argument("question", nargs=-1)
@click.option("--k", default=10, type=int, help="Number of candidates to recall")
@click.pass_context
def query(ctx, question, k):
    """Run the retrieval loop on QUESTION and print the answer."""
    if not question:
        raise click.UsageError("query needs a question string")
    q = " ".join(question)
    m = _build_memory(ctx)
    # First, plain recall — returns top-k candidates fast.
    hits = m.recall(q, k=k)
    click.echo(f"[recall] {len(hits)} hits")
    for h in hits[:5]:
        click.echo(f"  - {h.memory_id[:8]} | {h.text[:80]} | score={h.score:.3f}")
    # Then the full retrieval loop if available.
    try:
        from .retrieve.loop import RetrievalLoop
        loop = RetrievalLoop(
            graph=m.graph,
            embeddings=m.embeddings,
            llm=m.llm,
            token_counter=m.token_counter,
        )
        res = loop.query(q)
        click.echo("\n[answer]")
        click.echo(res.text)
        click.echo(f"\n[tokens] {res.token_usage}")
    except Exception as e:  # pragma: no cover
        click.echo(f"\n[loop skipped] {type(e).__name__}: {e}", err=True)
        # Fall back to reflect()
        ans = m.reflect(q)
        click.echo("\n[reflect]")
        click.echo(ans)


@cli.command()
@click.option("--host", default="127.0.0.1", help="HTTP bind host")
@click.option("--port", default=8765, type=int, help="HTTP bind port")
@click.pass_context
def serve(ctx, host, port):
    """Start a FastAPI HTTP server with /v1/retain /v1/recall /v1/query."""
    try:
        from fastapi import FastAPI, HTTPException  # type: ignore
        import uvicorn  # type: ignore
    except ImportError:
        raise click.UsageError("serve needs fastapi + uvicorn (already in [project.dependencies])")

    app = FastAPI(title="MRAgent-OSS", version=__version__)
    state = {"memory": _build_memory(ctx)}

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__, "stats": state["memory"].stats()}

    @app.post("/v1/retain")
    def retain(body: dict):
        try:
            mid = state["memory"].retain(
                body["content"], kind=body.get("kind", "fact"), metadata=body.get("metadata")
            )
            return {"memory_id": mid}
        except Exception as e:
            raise HTTPException(500, str(e))

    @app.post("/v1/recall")
    def recall(body: dict):
        hits = state["memory"].recall(
            body["query"], k=body.get("k", 10), scope=body.get("scope", "confirmed")
        )
        return {"hits": [h.__dict__ for h in hits]}

    @app.post("/v1/reflect")
    def reflect(body: dict):
        return {"answer": state["memory"].reflect(body["query"], k=body.get("k", 10))}

    @app.post("/v1/query")
    def query(body: dict):
        try:
            from .retrieve.loop import RetrievalLoop
            loop = RetrievalLoop(
                graph=state["memory"].graph,
                embeddings=state["memory"].embeddings,
                llm=state["memory"].llm,
                token_counter=state["memory"].token_counter,
            )
            res = loop.query(body["question"])
            return {"text": res.text, "token_usage": res.token_usage}
        except Exception as e:
            raise HTTPException(500, str(e))

    click.echo(f"mragent serving on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")


@cli.group()
def mcp():
    """MCP server commands."""


@mcp.command(name="serve")
def mcp_serve():
    """Start the MCP stdio server (Claude Code, OpenCode, Cursor, ...)."""
    from .mcp_server import main as mcp_main
    mcp_main()


@mcp.command(name="claude-code")
def mcp_claude_code():
    """Print the Claude Code install recipe and JSON config snippet."""
    from .adapters.claude_code import get_install_snippet, get_one_liner
    click.echo("# One-liner (run in any shell):")
    click.echo(get_one_liner())
    click.echo("")
    click.echo("# Add to ~/.config/claude/settings.json or .mcp.json in your project:")
    click.echo(json.dumps(get_install_snippet(), indent=2))


@cli.command()
@click.pass_context
def status(ctx):
    """Print database stats."""
    m = _build_memory(ctx)
    click.echo(json.dumps(m.stats(), indent=2))


@cli.command()
def version():
    """Print the mragent version."""
    click.echo(__version__)


if __name__ == "__main__":
    cli(obj={})