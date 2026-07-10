"""
Stage 1 of the MRAgent ingestion pipeline — REWRITE.

Calls the LLM with the 9-rule REWRITE_SYSTEM_PROMPT, parses the JSON
response, and validates the IDs against the input ``origin`` and the
integer ids in the input sentence list.

The signature is intentionally narrow: take a list of ``{"id", "text"}``
dict, return a normalised dict with the shape documented in
:data:`mragent_oss.llm.prompts.REWRITE_SYSTEM_PROMPT`.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from ..llm.client import LLMClient
from ..llm.prompts import REWRITE_SYSTEM_PROMPT


class RewriteError(ValueError):
    """Raised when the LLM's REWRITE output is malformed."""


def _extract_json(text: str) -> Dict[str, Any]:
    """Tolerantly extract a JSON object from an LLM response.

    Strips markdown fences if present, then walks the first ``{`` to the
    matching ``}`` so the model can prefix its reply with prose.
    """
    s = text.strip()
    # Strip ```json ... ``` fences.
    if s.startswith("```"):
        # First line is the fence; last ``` ends the block.
        first_nl = s.find("\n")
        if first_nl != -1:
            s = s[first_nl + 1 :]
        if s.endswith("```"):
            s = s[: -3]
        s = s.strip()
    if not s.startswith("{"):
        # Find the first '{' and parse from there.
        i = s.find("{")
        if i == -1:
            raise RewriteError(f"no JSON object found in response: {text!r}")
        s = s[i:]
    # Find matching closing brace.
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
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = j
                break
    if end == -1:
        raise RewriteError(f"unterminated JSON object in response: {text!r}")
    s = s[: end + 1]
    try:
        return json.loads(s)
    except json.JSONDecodeError as exc:
        raise RewriteError(f"invalid JSON from LLM: {exc}; raw={text!r}") from exc


def rewrite_dialogue(
    client: LLMClient,
    sentences: List[Dict[str, Any]],
    origin: str,
    conversation_time: str,
    *,
    model: Optional[str] = None,
    max_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Run the REWRITE stage.

    Parameters
    ----------
    client:
        An :class:`LLMClient` instance.
    sentences:
        List of ``{"id": int, "text": str}`` dicts in the order they
        appear in the dialogue.
    origin:
        Dialogue identifier echoed back in the LLM's response.
    conversation_time:
        ISO-8601 timestamp of the conversation; used for absolute-date
        resolution.
    model, max_tokens:
        Per-call overrides.

    Returns
    -------
    A dict with keys ``origin``, ``sentences`` (list of rewritten
    sentences), ``topics`` (list of topic dicts), ``personal_sentences``
    (list of int ids).
    """
    if not sentences:
        return {"origin": origin, "sentences": [], "topics": [], "personal_sentences": []}

    payload = json.dumps(
        {"origin": origin, "conversation_time": conversation_time, "sentences": sentences}
    )
    resp = client.chat(
        messages=[
            {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": payload},
        ],
        temperature=0.0,
        model=model,
        max_tokens=max_tokens,
    )
    parsed = _extract_json(resp.content)
    _validate_rewrite(parsed, sentences, origin)
    return parsed


def _validate_rewrite(
    parsed: Dict[str, Any], original: List[Dict[str, Any]], origin: str
) -> None:
    """Rule 9 (identity) + shape checks; raises :class:`RewriteError`."""
    if parsed.get("origin") != origin:
        raise RewriteError(
            f"REWRITE echoed origin={parsed.get('origin')!r}, expected {origin!r}"
        )
    out_sentences = parsed.get("sentences") or []
    if not isinstance(out_sentences, list):
        raise RewriteError("REWRITE: 'sentences' must be a list")
    in_ids = {int(s["id"]) for s in original}
    out_ids: set[int] = set()
    for s in out_sentences:
        if "id" not in s or "text" not in s:
            raise RewriteError(f"REWRITE: sentence missing id/text: {s!r}")
        sid = int(s["id"])
        if sid in out_ids:
            raise RewriteError(f"REWRITE: duplicate sentence id {sid}")
        out_ids.add(sid)
        if sid not in in_ids:
            raise RewriteError(f"REWRITE: output id {sid} not in input ids {in_ids}")
    # We do NOT require every input id to be present — the LLM may
    # reroute personal sentences into the personal_sentences list. But
    # we do require that the union of regular + personal ids is exactly
    # the input id set.
    personal = parsed.get("personal_sentences") or []
    if not isinstance(personal, list):
        raise RewriteError("REWRITE: 'personal_sentences' must be a list")
    personal_set = {int(x) for x in personal}
    union = out_ids | personal_set
    missing = in_ids - union
    if missing:
        raise RewriteError(
            f"REWRITE: missing sentence ids after rewrite: {sorted(missing)}"
        )
    extra = union - in_ids
    if extra:
        raise RewriteError(
            f"REWRITE: extra sentence ids in output: {sorted(extra)}"
        )
    if "topics" in parsed and not isinstance(parsed["topics"], list):
        raise RewriteError("REWRITE: 'topics' must be a list")
