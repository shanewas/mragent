"""
MRAgent-OSS v0.1 — pluggable open-source agentic memory layer.

A faithful open-source implementation of MRAgent (NUS, arXiv:2606.06036):
the Cue-Tag-Content graph + mid-reasoning pruning loop. Single-file
SQLite default, OpenAI-compatible LLM client, three-stage ingestion
pipeline, and a six-verb public Python API.

The retrieval loop, MCP server, CLI, and framework adapters are out of
scope for the core package and live in separate opt-in packages
(``mragent-mcp``, ``mragent-bench``, etc.) — see POSITION-A1-MINIMAL-V0.1.md.

Quickstart::

    from mragent import Memory, MemoryConfig

    m = Memory(MemoryConfig(db_path=":memory:", llm_api_key="dummy"))
    mid = m.retain("Nate won a goldfish at the fair.")
    print(m.recall("What did Nate win?"))
    m.close()
"""

from ._version import __version__
from .api import Memory, MemoryConfig, MemoryHit

__all__ = ["Memory", "MemoryConfig", "MemoryHit", "__version__"]
