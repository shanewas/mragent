"""Tests for the answer synthesis helper."""
from mragent_oss.retrieve.answer import synthesize_answer
from mragent_oss.retrieve.types import RetrievedEvent


def _ev(text, eid="1"):
    return RetrievedEvent(event_id=eid, text=text, source_tool="edges_by_tag")


def test_synthesize_answer_basic():
    out = synthesize_answer("What did Nate win?", [_ev("a goldfish", "1")])
    assert isinstance(out, str)
    assert len(out) > 0


def test_synthesize_answer_empty_evidence():
    out = synthesize_answer("Q?", [])
    assert "don't know" in out.lower() or out == ""


def test_synthesize_answer_with_category():
    out = synthesize_answer("Q?", [_ev("answer", "1")], category="1")
    assert isinstance(out, str)