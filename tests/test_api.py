"""Tests for the public Memory API."""
import os
import tempfile

import pytest

from mragent_oss import Memory, MemoryConfig, MemoryHit


@pytest.fixture
def memory():
    return Memory(MemoryConfig(db_path=":memory:", llm_api_key="dummy", embeddings_backend="deterministic"))


def test_memory_instantiation(memory):
    assert memory is not None


def test_retain_returns_id(memory):
    mid = memory.retain("Nate won a goldfish at the fair.")
    assert isinstance(mid, str) and mid
    assert mid in memory.graph.episode_events


def test_recall_returns_hits(memory):
    memory.retain("Nate won a goldfish at the fair.")
    memory.retain("Nafiz studies engineering.")
    hits = memory.recall("What did Nate win?", k=5)
    assert isinstance(hits, list)
    assert all(isinstance(h, MemoryHit) for h in hits)
    assert any("Nate won" in h.text for h in hits)


def test_tentative_excluded_by_default(memory):
    memory.retain("Nate won a goldfish at the fair.")
    memory.tentative("Maybe also poker?")
    hits = memory.recall("Nate", k=10)
    confirmed_texts = [h.text for h in hits]
    assert "Maybe also poker?" not in confirmed_texts


def test_promote(memory):
    mid = memory.tentative("Hypothesis: Nate enjoys poker.")
    memory.promote(mid)
    hits = memory.recall("poker", k=5)
    assert any(h.memory_id == mid for h in hits)


def test_prune(memory):
    mid = memory.retain("Will be pruned.")
    memory.prune(mid, reason="test")
    hits = memory.recall("pruned", k=5)
    assert not any(h.memory_id == mid for h in hits)


def test_stats(memory):
    memory.retain("Nate won a goldfish at the fair.")
    memory.retain("Ema lives in Tokyo.")
    memory.tentative("c")
    stats = memory.stats()
    assert stats["events"] == 3
    # Cues are populated from the auto-link-by-tokens path in retain/tentative.
    assert stats["cues"] >= 3


def test_sqlite_persistence():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    try:
        m = Memory(MemoryConfig(db_path=path, llm_api_key="dummy", embeddings_backend="deterministic"))
        m.retain("Ema lives in Tokyo.")
        m.retain("Nafiz studies engineering.")
        del m
        m2 = Memory(MemoryConfig(db_path=path, llm_api_key="dummy", embeddings_backend="deterministic"))
        hits = m2.recall("Where does Ema live?", k=3)
        assert any("Tokyo" in h.text for h in hits)
    finally:
        os.unlink(path)