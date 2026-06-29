"""Host-framework adapters for MRAgent-OSS.

This package contains user-installable recipes / glue code that wires
``mragent`` into specific agent frameworks. v0.1 ships only the
**Claude Code** wedge adapter (proof of pluggability); other adapters
live in user-contributed packages until they prove their worth.

Why an adapter at all when the MCP server covers everything?
-----------------------------------------------------------
The MCP server covers any agent that speaks MCP — Claude Code, OpenCode,
Cursor, Continue, Goose, Windsurf, VS Code, Gemini CLI, ChatGPT desktop.
The adapters in this package exist for two narrower cases:

1. **Native tool-call integration** — when the host framework exposes
   hooks for registering native tools (not via MCP) — e.g. Hermes's
   plugin entry points.
2. **Lifecycle hooks** — auto-retain on every conversation turn, or
   auto-inject recalled memories into the system prompt before every
   LLM call. The MCP server cannot do this for every host.
"""

from .claude_code import get_install_snippet, get_one_liner

__all__ = ["get_install_snippet", "get_one_liner"]