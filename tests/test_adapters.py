"""Tests for the Claude Code adapter."""
from mragent_oss.adapters import claude_code


def test_get_install_snippet():
    snippet = claude_code.get_install_snippet()
    assert "mcpServers" in snippet
    assert "mragent" in snippet["mcpServers"]
    server = snippet["mcpServers"]["mragent"]
    assert server["command"] == "mragent"
    assert "mcp" in server["args"] and "serve" in server["args"]
    assert "OPENAI_API_KEY" in server["env"]


def test_get_one_liner():
    one_liner = claude_code.get_one_liner()
    assert "claude mcp add mragent" in one_liner
    assert "stdio" in one_liner
    assert "mragent" in one_liner