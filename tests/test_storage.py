"""Tests for the storage layer."""
import os
import tempfile

import numpy as np
import pytest

from mragent_oss.core.graph import MemoryGraph, MemoryStatus
from mragent_oss.core.storage import MemoryStorage, SQLiteStorage, make_storage


def test_memory_storage_roundtrip():
    g = MemoryGraph()
    g.add_event(text="hello", tag="greeting")
    s = MemoryStorage()
    s.save_graph(g)
    g2 = s.load_graph()
    assert "hello" in [e.text for e in g2.episode_events.values()]


def test_sqlite_storage_roundtrip():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    try:
        g = MemoryGraph()
        emb = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        g.add_event(text="alpha", tag="x", embedding=emb)
        g.add_event(text="beta", tag="y", status=MemoryStatus.TENTATIVE)
        s = SQLiteStorage(path)
        s.save_graph(g)
        g2 = s.load_graph()
        assert "alpha" in [e["text"] if isinstance(e, dict) else e.text for e in g2.episode_events.values()]
        assert "beta" in [e["text"] if isinstance(e, dict) else e.text for e in g2.episode_events.values()]
    finally:
        os.unlink(path)


def test_sqlite_storage_in_memory():
    s = SQLiteStorage(":memory:")
    g = MemoryGraph()
    g.add_event(text="ephemeral")
    s.save_graph(g)
    g2 = s.load_graph()
    assert any((e.get("text") if isinstance(e, dict) else e.text) == "ephemeral" for e in g2.episode_events.values())


def test_make_storage_factory_memory():
    s = make_storage(None)
    assert isinstance(s, MemoryStorage)


def test_make_storage_factory_sqlite():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    try:
        s = make_storage(path)
        assert isinstance(s, SQLiteStorage)
    finally:
        os.unlink(path)