"""
mragent-oss — pluggable open-source agentic memory layer.

A faithful open-source implementation of MRAgent (NUS, arXiv:2606.06036):
the Cue-Tag-Content graph + mid-reasoning pruning loop. Single-file
SQLite default, OpenAI-compatible LLM client, three-stage ingestion
pipeline, retrieval loop, MCP server, CLI, and HTTP server — all in
one package.

Quickstart::

    from mragent_oss import Memory, MemoryConfig

    m = Memory(MemoryConfig(db_path="~/.mragent/store.db"))
    mid = m.retain("Nate won a goldfish at the fair.")
    hits = m.recall("What did Nate win?", k=5)
    for h in hits:
        print(h.memory_id, h.text, h.score)

Drop into Claude Code in 30 seconds::

    claude mcp add mragent --transport stdio \\
        --command "mragent" --args "mcp serve" \\
        --env OPENAI_API_KEY="$OPENAI_API_KEY"

See https://github.com/shanewas/mragent for the full documentation.
"""

from ._version import __version__
from .api import Memory, MemoryConfig, MemoryHit

__all__ = ["Memory", "MemoryConfig", "MemoryHit", "__version__"]
