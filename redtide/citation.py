"""Run-scoped evidence provenance. Lexical overlap is a triage hint, NOT entailment."""
import json
import re
from .retrieval import tokenize

CITE = re.compile(r"\[((?:KB|CASE|IMG|TS|WEB|TOOL)[A-Z0-9]+(?:-[A-Z0-9]+)*)\]", re.I)

def evidence_registry(state, facts=()):
    sources = {}
    for wrapped in state.get("evidence", []):
        doc = wrapped.get("doc", {})
        if doc.get("id"):
            sources[doc["id"].upper()] = doc
    for row in state.get("web_evidence", []):
        if row.get("url") and re.fullmatch(r"WEB[0-9]+",row.get("id","")):
            sources[row["id"]] = row
    for case in state.get("cases", []):
        if case.get("id"):
            sources[case["id"].upper()] = case
    for prefix, key in (("IMG", "image_observations"), ("TS", "timeseries_observations")):
        for i, item in enumerate(state.get(key, []), 1):
            sources[f"{prefix}{i}"] = item
    for i, fact in enumerate(facts, 1):
        if isinstance(fact.get("result"), dict) and "error" not in fact["result"]:
            sources[f"TOOL{i}"] = fact
    return sources

def check_report(report, state, facts=()):
    sources = evidence_registry(state, facts)
    ids = {i.upper() for i in CITE.findall(report or "")}
    unknown = sorted(ids - set(sources))
    cited_segments, uncited, weak = 0, [], []
    for segment in re.split(r"[。！？；\n]+", report or ""):
        segment = segment.strip()
        if len(segment) < 12 or segment.startswith("#"):
            continue
        if segment.startswith(("**问题**", "**置信度与数据缺口**")):
            continue
        refs = {i.upper() for i in CITE.findall(segment)}
        if not refs:
            uncited.append(segment[:180])
            continue
        cited_segments += 1
        claim = set(tokenize(CITE.sub("", segment)))
        corpus = set(tokenize(json.dumps([sources[i] for i in sorted(refs) if i in sources], ensure_ascii=False)))
        if claim and len(claim & corpus) / len(claim) < 0.20:
            weak.append(segment[:180])
    return {"provenance_ok": bool(ids) and not unknown, "cited_ids": sorted(ids),
            "unknown_ids": unknown, "cited_segments": cited_segments,
            "uncited_segment_candidates": uncited[:20], "weak_overlap_candidates": weak[:20],
            "semantic_status": "not_verified", "method": "run_scoped_ids_and_lexical_triage"}
