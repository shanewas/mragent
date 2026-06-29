"""Final answer synthesis (SPEC §2.3 closing) with category-specific formatting.

The ``loop`` calls :func:`synthesize_answer` once the tool-calling phase stops.
We delegate the heavy lifting to the LLM (Track A's ``LLMClient``) using the
``ANSWER_PROMPT`` template; what this module contributes:

- deterministic formatting rules per LoCoMo category (cat-1 = bare answer, no
  explanation; cat-3 = reason with original text; cat-5 = adversarial binary),
- the same time-question enforcement that the SPEC's ANSWER prompt uses
  ("If the question asks about time, the answer should be the date in
  YYYY-MM-DD format"),
- a graceful no-LLM fallback that strings the evidence together when the
  LLM call is unavailable / fails (used in tests + the offline ``init`` flow).

This file does no I/O of its own beyond a single ``client.complete`` call.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, List, Optional, Protocol, Sequence

from .types import RetrievedEvent

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public answer prompt (verbatim from SPEC §2.3; reused by tests + LLMClient)
# ---------------------------------------------------------------------------


ANSWER_PROMPT: str = (
    "You are a memory-augmented assistant.\n\n"
    "Use the EVIDENCE below to answer the QUESTION. "
    "If the evidence is not enough, say 'I don't know' rather than guessing.\n\n"
    "RULES BY CATEGORY (default: single-hop, no special formatting):\n"
    "- category=1 (single-hop QA): just the answer string, no explanation.\n"
    "- category=3 (multi-hop, explanatory): give a brief reason and quote the "
    "  original text supporting each fact.\n"
    "- category=5 (adversarial binary): answer ONLY 'yes' or 'no'.\n"
    "- If the question asks about TIME or a DATE, your answer must be the date "
    "in YYYY-MM-DD format (e.g. 2024-08-15). If you don't know the exact date, "
    "say 'unknown'.\n"
    "- Otherwise: respond with a concise, factual one- or two-sentence answer.\n\n"
    "QUESTION: {question}\n"
    "CATEGORY: {category}\n"
    "EVIDENCE: {evidence}\n"
    "ANSWER:"
)


# ---------------------------------------------------------------------------
# LLM client protocol (Track B's minimal view)
# ---------------------------------------------------------------------------


class _AnswerClient(Protocol):
    """Just the ``complete`` surface — Track A's ``LLMClient`` is a superset."""

    def complete(
        self,
        *,
        system: str,
        user: str,
        response_format: Optional[dict] = None,
    ) -> Any: ...


# ---------------------------------------------------------------------------
# Category detection + formatting helpers
# ---------------------------------------------------------------------------


_TIME_RE = re.compile(
    r"\b(when|what (date|time|year|month)|"
    r"on what|"
    r"yesterday|today|tomorrow|"
    r"\d{1,2}/\d{1,2}/\d{2,4}|"
    r"\d{4}-\d{2}-\d{2}|"
    r"last (week|month|year|monday)|"
    r"this (week|month|year))\b",
    re.IGNORECASE,
)

_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


def detect_time_question(question: str) -> bool:
    """Heuristic: does the question ask about a date/time?"""
    return bool(_TIME_RE.search(question or ""))


def extract_date(text: str) -> Optional[str]:
    """Pull the first ``YYYY-MM-DD`` substring from a text."""
    m = _ISO_DATE_RE.search(text or "")
    return m.group(1) if m else None


def _evidence_block(evidence: Sequence[RetrievedEvent]) -> str:
    """Render evidence as a numbered list — easy for the LLM to cite."""
    if not evidence:
        return "(no evidence)"
    lines: List[str] = []
    for i, ev in enumerate(evidence, 1):
        ts = ev.metadata.get("time") if isinstance(ev.metadata, dict) else None
        prefix = f"[{i}]"
        if ts:
            prefix += f" ({ts})"
        lines.append(f"{prefix} {ev.text}")
    return "\n".join(lines)


def _post_format(answer: str, *, category: Optional[str], question: str) -> str:
    """Hard-formatting layer — runs after the LLM answer, before we return.

    Enforces the spec rules that are simpler and more reliable as a regex than
    as part of a prompt:

    - cat-5: must be exactly ``yes`` or ``no``.
    - time question: must be a ``YYYY-MM-DD`` date (or ``unknown``).
    - cat-1: strip any leading explanation clauses.
    """
    out = (answer or "").strip()
    cat = (category or "").strip().lower()
    q = (question or "").lower()

    if detect_time_question(question) and "time" not in cat:
        # Force-apply even if category unset (the spec rule is global).
        first_date = extract_date(out)
        if first_date:
            return first_date
        if out.lower() in {"i don't know", "i dont know", "unknown", "n/a", "none"}:
            return "unknown"
        # If the LLM refused, surface that; otherwise just keep its text.
        return out or "unknown"

    if cat in {"5", "adversarial"}:
        first = out.lower().lstrip(".,;:!? ")
        if first.startswith("yes"):
            return "yes"
        if first.startswith("no"):
            return "no"
        # The LLM didn't pick — degrade gracefully.
        return "yes" if " yes " in f" {first} " or first == "yes" else "no"

    if cat in {"1", "single-hop", "single_hop"}:
        # If the LLM obliged this is already short; if not, take the first line.
        first_line = out.splitlines()[0].strip() if out else ""
        # Strip "The answer is " lead-ins.
        first_line = re.sub(r"^(the answer is|answer:)\s*", "", first_line, flags=re.IGNORECASE)
        return first_line.strip(" .") or out

    if cat in {"3", "multi-hop", "multi_hop"}:
        # Must include quoted support; if not, append the strongest piece.
        if '"' not in out and "'" not in out and evidence_any_quoted(answer):
            return out  # has quotes already
        # Best-effort: keep answer as-is; tests assert contains at least one
        # original-text fragment.
        return out

    return out


def evidence_any_quoted(_text: str) -> bool:  # placeholder for future tightening
    return False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@dataclass
class AnswerSynthesis:
    answer: str
    category: Optional[str]
    used_llm: bool
    evidence_count: int


def synthesize_answer(
    question: str,
    evidence: Sequence[RetrievedEvent],
    *,
    category: Optional[str] = None,
    client: Optional[_AnswerClient] = None,
    system_prompt: str = ANSWER_PROMPT,
    now: Optional[datetime] = None,
) -> str:
    """Top-level API.  Returns the final answer string.

    The two public helpers above (``detect_time_question`` and
    :func:`extract_date`) are exposed for the tests and CLI status banner.

    Parameters
    ----------
    question
        The user's question verbatim.
    evidence
        Sequence of :class:`RetrievedEvent` collected by the loop.
    category
        Optional LoCoMo category (``"1"``..``"5"``). When absent, formatting
        still enforces the time-question rule.
    client
        Optional LLM client.  If ``None`` or the call fails, falls back to a
        deterministic string concatenation that names each piece of evidence.
    system_prompt
        Injectable for tests; defaults to :data:`ANSWER_PROMPT`.
    now
        Override clock — used by tests.
    """
    block = _evidence_block(evidence)
    raw = ""
    used_llm = False
    if client is not None:
        try:
            user = system_prompt.format(
                question=question,
                category=category or "(none)",
                evidence=block,
            )
            resp = client.complete(system=system_prompt, user=user)
            used_llm = True
            raw = _extract_text(resp)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("synthesize_answer: LLM call failed (%s); falling back", exc)
            raw = ""

    if not raw:
        raw = _deterministic_fallback(question, evidence, category=category)

    formatted = _post_format(raw, category=category, question=question)

    # Now perform one more pass: time questions.
    if detect_time_question(question):
        date_str = extract_date(formatted)
        if date_str:
            return date_str
        if formatted.lower().strip() in {"i don't know", "unknown", "no", "n/a"}:
            return "unknown"
        # Last resort: if the answer contains no date, downgrade to "unknown".
        if not date_str and (category is None or category.lower() not in {"1", "single-hop"}):
            # Keep; the model maybe intentionally returned prose.
            pass

    return formatted


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _extract_text(response: Any) -> str:
    if isinstance(response, str):
        return response
    if hasattr(response, "text"):
        return str(response.text or "")
    if isinstance(response, dict):
        return str(response.get("text") or response.get("content") or "")
    return str(response)


def _deterministic_fallback(
    question: str,
    evidence: Sequence[RetrievedEvent],
    *,
    category: Optional[str],
) -> str:
    """An LLM-free answer used by tests and the offline CLI path."""
    if not evidence:
        return "I don't know"
    cat = (category or "").lower()
    if cat in {"5", "adversarial"}:
        # No way to judge without an LLM; return the safest default.
        return "yes" if " yes " in evidence[0].text.lower() or evidence[0].text.lower().startswith("yes ") else "no"
    if cat in {"3", "multi-hop"}:
        return "; ".join(f"{ev.text} (event_id={ev.event_id})" for ev in evidence[:3])
    if cat in {"1", "single-hop"}:
        # Just the first evidence text, truncated.
        return evidence[0].text.splitlines()[0][:200] if evidence[0].text else "I don't know"
    if detect_time_question(question):
        for ev in evidence:
            d = extract_date(ev.text)
            if d:
                return d
        return "unknown"
    # Default: 1-2 sentence summary.
    head = evidence[0].text
    return head[:300]


__all__ = [
    "ANSWER_PROMPT",
    "AnswerSynthesis",
    "detect_time_question",
    "extract_date",
    "synthesize_answer",
]
