"""Bounded, valid JSON context; never split an encoded object in the middle."""
import json

def pack(items, max_chars=3000):
    kept = []
    items = list(items or [])
    for item in items:
        candidate = {"items": kept + [item], "omitted": len(items) - len(kept) - 1}
        if len(json.dumps(candidate, ensure_ascii=False)) <= max_chars:
            kept.append(item)
    return json.dumps({"items": kept, "omitted": len(items) - len(kept)}, ensure_ascii=False)
