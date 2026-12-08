"""Tolerant parsing helpers shared by every agent.

Real models wrap JSON in code fences, add a sentence of preamble, or return a
bare array where an object was documented. These helpers recover the payload
instead of letting one malformed response kill a run.
"""
from __future__ import annotations

import json
import re
from typing import Any


def extract_json(text: str) -> Any:
    """Recover the first valid JSON value from an LLM response."""
    if not text:
        raise ValueError("empty output")
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    candidates = [fence.group(1), text] if fence else [text]
    for cand in candidates:
        cand = cand.strip()
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = cand.find(opener), cand.rfind(closer)
        if 0 <= start < end:
            try:
                return json.loads(cand[start:end + 1])
            except json.JSONDecodeError:
                pass
    raise ValueError(f"cannot parse JSON: {text[:120]}")


def clip(text: str, n: int = 160) -> str:
    text = "" if text is None else str(text)
    return text if len(text) <= n else text[:n] + "…"


# Kept as a private alias because older modules imported `_clip`
_clip = clip


def normalize_hypotheses(data: Any) -> list[dict]:
    """Coerce parsed JSON into a flat list of hypothesis dicts.

    Accepts {"hypotheses": [...]}, a bare array, or list-wrapped items; anything
    unusable yields [], which callers treat as a parse failure.
    """
    if isinstance(data, dict):
        data = data.get("hypotheses", data)
    items = data if isinstance(data, list) else [data]
    out: list[dict] = []
    for h in items:
        if isinstance(h, dict):
            out.append(h)
        elif isinstance(h, list):
            out.extend(x for x in h if isinstance(x, dict))
    return out
