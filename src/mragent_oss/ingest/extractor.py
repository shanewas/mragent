"""
Stage 3 of the MRAgent ingestion pipeline — EXTRACT_KEYWORD.

Calls the LLM with the KEYWORD_SYSTEM_PROMPT and parses the resulting
``Dict[sentence_id, List[keyword]]`` map.

Verbatim-from-text keyword extraction is critical: retrieval depends
on substring overlap, so the LLM is forbidden to paraphrase.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from ..llm.client import LLMClient
from ..llm.prompts import EVENT_KEYWORDS_SYSTEM_PROMPT, KEYWORD_SYSTEM_PROMPT


def _extract_json(text: str) -> Any:
    s = text.strip()
    if s.startswith("```"):
        first_nl = s.find("\n")
        if first_nl != -1:
            s = s[first_nl + 1 :]
        if s.endswith("```"):
            s = s[: -3]
        s = s.strip()
    if not s.startswith(("{", "[")):
        i = min((s.find("{"), s.find("[")), key=lambda x: x if x >= 0 else 10**9)
        if i == 10**9:
            raise ValueError(f"no JSON in response: {text!r}")
        s = s[i:]
    open_ch, close_ch = ("{", "}") if s.startswith("{") else ("[", "]")
    depth = 0
    end = -1
    in_str = False
    escape = False
    for j, ch in enumerate(s):
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                end = j
                break
    if end == -1:
        raise ValueError(f"unterminated JSON in response: {text!r}")
    return json.loads(s[: end + 1])


def extract_keywords(
    client: LLMClient,
    sentences: List[Dict[str, Any]],
    *,
    model: Optional[str] = None,
    max_tokens: Optional[int] = None,
) -> Dict[int, List[str]]:
    """Run the EXTRACT_KEYWORD stage for a list of sentences at once.

    Returns
    -------
    ``Dict[sentence_id, List[keyword]]`` — every input id is present,
    with an empty list if the LLM produced no keywords.
    """
    if not sentences:
        return {}
    payload = json.dumps([{"id": int(s["id"]), "text": s["text"]} for s in sentences])
    resp = client.chat(
        messages=[
            {"role": "system", "content": KEYWORD_SYSTEM_PROMPT},
            {"role": "user", "content": payload},
        ],
        temperature=0.0,
        model=model,
        max_tokens=max_tokens,
    )
    raw = _extract_json(resp.content)
    if not isinstance(raw, dict):
        raise ValueError(f"EXTRACT_KEYWORD: expected dict, got {type(raw).__name__}")

    out: Dict[int, List[str]] = {}
    for s in sentences:
        sid = int(s["id"])
        kws = raw.get(str(sid)) or raw.get(sid) or []
        if not isinstance(kws, list):
            raise ValueError(f"EXTRACT_KEYWORD: keywords for {sid} not a list")
        # Ensure every keyword appears verbatim in the sentence text.
        text_lower = s["text"]
        cleaned = [k for k in kws if isinstance(k, str) and k and k in text_lower]
        out[sid] = cleaned
    return out


def extract_event_keywords(
    client: LLMClient,
    event_id: int,
    text: str,
    *,
    model: Optional[str] = None,
    max_tokens: Optional[int] = 200,
) -> List[str]:
    """Run the EXTRACT_KEYWORD stage for a single event."""
    payload = json.dumps({"id": int(event_id), "text": text})
    resp = client.chat(
        messages=[
            {"role": "system", "content": EVENT_KEYWORDS_SYSTEM_PROMPT},
            {"role": "user", "content": payload},
        ],
        temperature=0.0,
        model=model,
        max_tokens=max_tokens,
    )
    raw = _extract_json(resp.content)
    if not isinstance(raw, dict) or "keywords" not in raw:
        raise ValueError(f"EXTRACT_EVENT_KEYWORD: bad response: {resp.content!r}")
    kws = raw["keywords"] or []
    return [k for k in kws if isinstance(k, str) and k and k in text]


def make_cue_text(keywords: List[str]) -> str:
    """Combine keywords into a single cue string (the retrieval loop indexes by it)."""
    seen = []
    seen_set = set()
    for k in keywords:
        kl = k.lower()
        if kl in seen_set:
            continue
        seen.append(kl)
        seen_set.add(kl)
    # Deduplicate adjacent words from a phrase list (cheap cleanup).
    return " ".join(seen)
