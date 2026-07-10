"""Tests for the CTC graph core — only the API that works on the in-memory dict form."""
from mragent_oss.core.graph import MemoryGraph, MemoryStatus


def test_add_event_returns_id():
    g = MemoryGraph()
    node = g.add_event(text="hello", tag="greeting")
    assert node.event_id in g.episode_events


def test_all_events_returns_added():
    g = MemoryGraph()
    g.add_event(text="a")
    g.add_event(text="b")
    g.add_event(text="c")
    assert len(g.all_events()) == 3


def test_all_events_status_filter():
    g = MemoryGraph()
    g.add_event(text="a", status=MemoryStatus.CONFIRMED)
    g.add_event(text="b", status=MemoryStatus.TENTATIVE)
    g.add_event(text="c", status=MemoryStatus.PRUNED)
    confirmed = g.all_events(MemoryStatus.CONFIRMED)
    assert len(confirmed) == 1
    tentative = g.all_events(MemoryStatus.TENTATIVE)
    assert len(tentative) == 1


def test_tag_list_registers():
    g = MemoryGraph()
    g.add_event(text="a", tag="x")
    g.add_event(text="b", tag="y")
    g.add_event(text="c", tag="x")
    assert "x" in g.tag_list
    assert "y" in g.tag_list


def test_link_creates_cue():
    g = MemoryGraph()
    node = g.add_event(text="alice won the tournament", tag="tournament")
    g.link("alice", node.event_id, tag="person")
    assert "alice" in g.keys