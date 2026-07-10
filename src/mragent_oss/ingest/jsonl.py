"""
JSONL reader for batch ingestion (LoCoMo-format compatible).

A LoCoMo-style JSONL file has one dialogue per line, where each dialogue
is a JSON object with at least::

    {
      "dialogue_id": "...",
      "conversation_time": "2024-03-15T10:00:00",
      "turns": [
        {"speaker": "...", "text": "...", "time": "..."},
        ...
      ]
    }

We don't enforce a rigid schema; :func:`iter_jsonl` yields raw dicts and
let the caller normalise. This is the A1 pattern: keep the loader thin,
let the pipeline validate.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator, Union


def iter_jsonl(path: Union[str, Path]) -> Iterator[Dict[str, Any]]:
    """Yield one dict per line of *path* (JSONL).

    Empty lines and lines beginning with ``#`` are skipped. Bad JSON
    raises :class:`ValueError` with the offending line number.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"jsonl file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON at {p}:{lineno}: {exc.msg} (col {exc.colno})"
                ) from exc
            if not isinstance(obj, dict):
                raise ValueError(
                    f"expected JSON object at {p}:{lineno}, got {type(obj).__name__}"
                )
            yield obj


def dialogue_to_sentences(
    dialogue: Dict[str, Any], speaker_alias: bool = True
) -> list[dict]:
    """Convert a LoCoMo-style ``dialogue`` to a flat sentence list.

    Each turn becomes one or more sentences (we split on ``.?!``). The
    integer ``id`` is the sentence's index in the resulting list, which
    is the contract REWRITE expects.
    """
    turns = dialogue.get("turns") or []
    out: list[dict] = []
    next_id = 0
    for ti, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        text = (turn.get("text") or "").strip()
        if not text:
            continue
        speaker = turn.get("speaker") or "speaker"
        # Split on sentence boundaries. Keep things simple — we don't
        # need a real tokenizer here.
        import re
        parts = [p.strip() for p in re.split(r"(?<=[.?!])\s+", text) if p.strip()]
        for part in parts:
            line = f"{speaker}: {part}" if speaker_alias else part
            out.append({"id": next_id, "text": line, "turn": ti})
            next_id += 1
    return out
