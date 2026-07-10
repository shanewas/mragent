"""Claude Code adapter for MRAgent-OSS.

Prints the exact install recipe a user pastes into their Claude Code
MCP configuration. The recipe is a JSON snippet, not a Python install
hook — Claude Code reads the snippet from ``~/.config/claude/settings.json``
(per-user) or ``.mcp.json`` (per-project) at startup.

Why one-liner + JSON snippet?
-----------------------------
The CLI surface mirrors how Claude Code's own ``claude mcp add`` works:
the one-liner registers the server in the user's global config; the
JSON snippet is what to commit into a project's ``.mcp.json`` so the
team gets mragent automatically.
"""

from __future__ import annotations

from typing import Any, Dict


def get_install_snippet() -> Dict[str, Any]:
    """Return the JSON snippet for ``.mcp.json`` or Claude settings.

    Example ``.mcp.json`` in a project root::

        {
            "mcpServers": {
                "mragent": {
                    "command": "mragent",
                    "args": ["mcp", "serve"],
                    "env": {
                        "OPENAI_API_KEY": "..."
                    }
                }
            }
        }
    """
    return {
        "mcpServers": {
            "mragent": {
                "command": "mragent",
                "args": ["mcp", "serve"],
                "env": {
                    "OPENAI_API_KEY": "${env:OPENAI_API_KEY}",
                },
            }
        }
    }


def get_one_liner() -> str:
    """Return the shell one-liner that registers mragent globally in Claude Code.

    Equivalent to clicking through the Claude Code UI's MCP setup, but
    reproducible in any CI / dotfiles repo.
    """
    return (
        'claude mcp add mragent --transport stdio '
        '--command "mragent" --args "mcp serve" '
        '--env OPENAI_API_KEY="$OPENAI_API_KEY"'
    )