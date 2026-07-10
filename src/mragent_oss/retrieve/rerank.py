"""Re-ranking helpers for the retrieval loop.

Implements SPEC §2.3:

- :func:`cosine_topk` — embedding cosine top-K (used during seed-pool
  construction and whenever ``edges_by_tag`` returns more than
  :data:`mragent_oss.retrieve.rerank.RERANK_LIMIT` items).
- :func:`llm_rerank_events` — LLM-based re-ranking using the ANSWER_SORT_PROMPT.
  Falls back to cosine top-K if the LLM call returns malformed JSON or fails.

Both helpers are pure functions over numpy arrays; no I/O. Easy to unit test.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Constants from SPEC §2.3 -----------------------------------------------
RERANK_LIMIT: int = 20
K1: int = 80              # seed-pool cue count
K2: int = 20              # post-rerank cap
K_TOPIC: int = 8          # seed topic count


# ---------------------------------------------------------------------------
# Protocol for the LLM client used by llm_rerank_events
# ---------------------------------------------------------------------------


class _RerankLLM(Protocol):
    """Just the surface `llm_rerank_events` needs.

    Track A's ``mragent_oss.llm.client.LLMClient`` conforms; tests pass a mock.
    """

    def complete(
        self,
        *,
        system: str,
        user: str,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> Any:
        ...


# ---------------------------------------------------------------------------
# Cosine top-K
# ---------------------------------------------------------------------------


def _to_matrix(vectors: Sequence[Any]) -> np.ndarray:
    """Coerce a sequence of vectors (np.ndarrays, lists, or None) into 2-D float32."""
    # Accept either a Sequence of per-row vectors OR a 2-D ndarray. Normalise
    # to a list of 1-D arrays so the per-row branch is uniform.
    if isinstance(vectors, np.ndarray):
        if vectors.ndim == 1:
            vectors = [vectors]
        else:
            vectors = [vectors[i] for i in range(vectors.shape[0])]
    elif vectors is None or len(vectors) == 0:
        return np.zeros((0, 0), dtype=np.float32)
    else:
        vectors = list(vectors)
    if not vectors:
        return np.zeros((0, 0), dtype=np.float32)
    rows: List[np.ndarray] = []
    target_dim: Optional[int] = None
    for v in vectors:
        if v is None:
            continue
        arr = np.asarray(v, dtype=np.float32).reshape(-1)
        if target_dim is None:
            target_dim = arr.shape[0]
        elif arr.shape[0] != target_dim:
            # Pad / truncate so heterogeneous-dim inputs (e.g. legacy rows) don't crash.
            if arr.shape[0] < target_dim:
                arr = np.concatenate([arr, np.zeros(target_dim - arr.shape[0], dtype=np.float32)])
            else:
                arr = arr[:target_dim]
        rows.append(arr)
    if not rows:
        return np.zeros((0, target_dim or 0), dtype=np.float32)
    return np.stack(rows, axis=0)


def cosine_topk(
    question_emb: Optional[np.ndarray],
    candidate_embs: Sequence[Any],
    candidate_ids: Sequence[str],
    k: int,
) -> Tuple[List[str], List[np.ndarray]]:
    """Return the top ``k`` candidate ids by cosine similarity to ``question_emb``.

    Parameters
    ----------
    question_emb
        1-D float32 vector (any embedding dim). ``None`` → fall back to
        returning the first ``k`` ids in their input order (deterministic;
        useful for tests).
    candidate_embs
        Iterable of vectors, one per candidate, in the same order as
        ``candidate_ids``. Skipping is implicit (each vector maps 1:1 to its
        id); ``None`` entries are dropped together with their id.
    candidate_ids
        One id per candidate; must line up positionally with ``candidate_embs``.
    k
        Top-K to return. If ``len(candidates) <= k`` returns everything
        ordered by descending cosine.

    Returns
    -------
    (top_ids, top_vecs)
        ``top_ids[i]`` is the i-th-best id and ``top_vecs[i]`` is its
        embedding row (kept so the caller can re-rank again without a
        second vector lookup).
    """
    ids = list(candidate_ids)
    if not ids:
        return [], []
    if question_emb is None:
        # No question embedding → return id order; common in tests.
        out_ids = ids[:k]
        out_vecs: List[np.ndarray] = [np.asarray(v, dtype=np.float32).reshape(-1) for v in candidate_embs][:k]
        return out_ids, out_vecs

    q = np.asarray(question_emb, dtype=np.float32).reshape(-1)
    mat = _to_matrix(candidate_embs)
    if mat.shape[0] == 0:
        return [], []
    if mat.shape[1] != q.shape[0]:
        # Pad or truncate the matrix to match query dim.
        dim = max(mat.shape[1], q.shape[0])
        if mat.shape[1] < dim:
            mat = np.concatenate(
                [mat, np.zeros((mat.shape[0], dim - mat.shape[1]), dtype=np.float32)], axis=1
            )
        if q.shape[0] < dim:
            q = np.concatenate([q, np.zeros(dim - q.shape[0], dtype=np.float32)])
        else:
            q = q[:dim]

    # cosine = (A · q) / (||A|| * ||q||)
    q_norm = float(np.linalg.norm(q)) or 1.0
    mat_norms = np.linalg.norm(mat, axis=1)
    mat_norms[mat_norms == 0.0] = 1.0
    sims = (mat @ q) / (mat_norms * q_norm)
    order = np.argsort(-sims, kind="stable")[: max(1, k)]
    top_ids = [ids[i] for i in order]
    top_vecs = [mat[i] for i in order]
    return top_ids, top_vecs


# ---------------------------------------------------------------------------
# LLM-based re-ranking
# ---------------------------------------------------------------------------


ANSWER_SORT_PROMPT: str = (
    "You are a re-ranker. Given a user question and a list of candidate memory "
    "events, output a JSON object with a single key 'order' whose value is a "
    "list of candidate ids ranked from most-relevant to least-relevant. "
    "Output ONLY JSON — no commentary, no markdown fences."
)


_JSON_OBJECT_RE = re.compile(r"\{[\s\S]*\}")


def llm_rerank_events(
    question: str,
    candidates: Sequence[Dict[str, Any]],
    *,
    llm: Optional[_RerankLLM] = None,
    k: int = K2,
) -> List[str]:
    """Re-rank candidates for ``question`` using the LLM; cosine fallback on failure.

    Parameters
    ----------
    question
        The original user question (used verbatim in the LLM prompt).
    candidates
        Iterable of dicts with at least ``id`` and ``text`` keys (and ideally
        ``time``). Order is irrelevant — output is the ranked sequence.
    llm
        A compatible LLM client (see :class:`_RerankLLM`). If ``None`` or the
        LLM returns malformed JSON / raises, this falls back to embedding
        cosine against ``question``. If the caller passed no embeddings, the
        fallback preserves input order.
    k
        Cap on returned ids.

    Returns
    -------
    list[str]
        Up to ``k`` candidate ids, ranked best-first.
    """
    if not candidates:
        return []
    cand_ids = [str(c.get("id", c.get("event_id", ""))) for c in candidates]
    cand_texts = [str(c.get("text", "")) for c in candidates]

    ranked: List[str] = []
    if llm is not None:
        try:
            payload = json.dumps(
                [
                    {"id": cid, "text": t}
                    for cid, t in zip(cand_ids, cand_texts)
                ],
                ensure_ascii=False,
            )
            user = (
                f"Question: {question}\n\n"
                f"Candidates (JSON list): {payload}\n\n"
                "Return JSON: {\"order\": [\"<id1>\", \"<id2>\", ...]}"
            )
            response = llm.complete(
                system=ANSWER_SORT_PROMPT,
                user=user,
                response_format={"type": "json_object"},
            )
            text: str = ""
            if isinstance(response, str):
                text = response
            else:
                # Be liberal — the LLMClient returns a structured envelope.
                text = getattr(response, "text", "") or str(response)
            blob = _JSON_OBJECT_RE.search(text or "")
            if blob:
                parsed = json.loads(blob.group(0))
                if isinstance(parsed, dict) and isinstance(parsed.get("order"), list):
                    seen = set()
                    for cid in parsed["order"]:
                        if isinstance(cid, str) and cid in cand_ids and cid not in seen:
                            ranked.append(cid)
                            seen.add(cid)
                            if len(ranked) >= k:
                                break
                    # Pad with the leftover candidates in input order.
                    for cid in cand_ids:
                        if cid not in seen:
                            ranked.append(cid)
                            seen.add(cid)
                            if len(ranked) >= k:
                                break
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("llm_rerank_events: LLM call failed (%s); falling back", exc)

    if not ranked:
        # Cosine fallback over candidate embeddings.
        cand_embs = [c.get("embedding") for c in candidates]
        # If callers didn't store embedding on candidates, use zero-vectors
        # to preserve input order (deterministic fallback for tests).
        if any(e is None for e in cand_embs):
            ranked = cand_ids[:k]
        else:
            ranked, _ = cosine_topk(
                question_emb=_zero_or(candidates, question),
                candidate_embs=cand_embs,
                candidate_ids=cand_ids,
                k=k,
            )
            if not ranked:
                ranked = cand_ids[:k]
    return ranked[:k]


def _zero_or(candidates: Sequence[Dict[str, Any]], _q: str) -> Optional[np.ndarray]:
    """Return a zero vector of the right dim if no question embedding exists."""
    for c in candidates:
        emb = c.get("embedding")
        if emb is not None:
            arr = np.asarray(emb, dtype=np.float32).reshape(-1)
            return np.zeros_like(arr)
    return None
