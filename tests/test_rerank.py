"""Tests for the rerank primitives."""
import numpy as np

from mragent_oss.retrieve.rerank import cosine_topk


def test_cosine_topk_basic():
    q = np.array([1.0, 0.0, 0.0])
    embs = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.7, 0.7, 0.0],
        [-1.0, 0.0, 0.0],
    ])
    ids = ["a", "b", "c", "d"]
    result = cosine_topk(q, embs, ids, k=2)
    top_ids, top_embs = result
    assert top_ids[0] == "a"
    assert top_ids[1] == "c"


def test_cosine_topk_handles_zero_vectors():
    q = np.array([1.0, 0.0])
    embs = np.array([[0.0, 0.0], [1.0, 0.0]])
    ids = ["zero", "one"]
    top_ids, _ = cosine_topk(q, embs, ids, k=2)
    assert "one" in top_ids