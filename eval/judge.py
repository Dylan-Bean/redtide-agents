"""Rule-based scorer for the multi-agent evaluation suites.

Scoring is intentionally deterministic: key-point synonyms + citation validity
+ required tool/modality evidence. The point of the harness is to compare code
changes, not to reward prose style, so every rule is explicit and reproducible.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PASS_SCORE = 0.6


def load_tasks(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def load_valid_ids() -> tuple[set[str], set[str]]:
    kb_ids = {json.loads(line)["id"]
              for line in (ROOT / "knowledge" / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
              if line.strip()}
    cases_path = ROOT / "knowledge" / "cases.jsonl"
    case_ids = set()
    if cases_path.exists():
        case_ids = {json.loads(line)["id"] for line in
                    cases_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    return kb_ids, case_ids


_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_SCIENTIFIC = re.compile(r"(\d+(?:\.\d+)?)[×x*·]10\^?([0-9⁰¹²³⁴⁵⁶⁷⁸⁹]+)")


def _expand_scientific(text: str) -> str:
    """Plain forms of every number written in scientific notation, appended so
    that a key point can match either writing: '5×10⁴' also reads as '50000'."""
    plain = []
    for match in _SCIENTIFIC.finditer(text):
        exponent = int(match.group(2).translate(_SUPERSCRIPTS))
        if abs(exponent) > 15:
            continue
        value = float(match.group(1)) * 10 ** exponent
        if value == int(value):
            plain.append(str(int(value)))
    return (" " + " ".join(plain)) if plain else ""


def _norm(text: str) -> str:
    """Lower-case and drop whitespace, unwrap thousands separators ("254,206"
    → "254206"), and append plain forms of scientific notation."""
    text = re.sub(r"\s+", "", text or "").lower()
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    return text + _expand_scientific(text)


def _tool_names(trace) -> set[str]:
    return {e.get("tool") for e in (trace.tool_calls if trace else []) if e.get("tool")}


def judge_task(task: dict, report: str, trace=None) -> dict:
    kb_ids, case_ids = load_valid_ids()
    report_norm = _norm(report)

    hits, misses = [], []
    for group in task.get("key_points", []):
        alts = [_norm(a) for a in group.split("|") if a.strip()]
        if any(alt and alt in report_norm for alt in alts):
            hits.append(group)
        else:
            misses.append(group)
    score = len(hits) / len(task["key_points"]) if task.get("key_points") else 0.0

    citation_ids = set(re.findall(r"\[((?:KB|CASE)[A-Z0-9]+(?:-[A-Z0-9]+)*)\]",
                                  report or "", flags=re.I))
    citation_ids = {c.upper() for c in citation_ids}
    valid_ids = kb_ids | case_ids
    cite_ok = True
    if task.get("must_cite"):
        cite_ok = bool(citation_ids) and citation_ids <= valid_ids
    elif citation_ids:
        cite_ok = citation_ids <= valid_ids

    has_case_cite = any(c.startswith("CASE") for c in citation_ids)
    case_ok = (not task.get("needs_case")) or has_case_cite

    used = _tool_names(trace)
    tool_ok = True
    if task.get("needs_threshold_tool"):
        tool_ok &= "check_warning_threshold" in used
    if task.get("needs_timeseries_tool"):
        tool_ok &= "analyze_timeseries" in used
    if task.get("needs_case_tool"):
        tool_ok &= "case_search" in used

    modality_ok = True
    if task.get("needs_image"):
        modality_ok &= "[IMG1]" in (report or "")
    if task.get("needs_series"):
        modality_ok &= "[TS1]" in (report or "")

    passed = bool(score >= PASS_SCORE and cite_ok and tool_ok
                  and modality_ok and case_ok)
    return {"score": round(score, 3), "hits": hits, "misses": misses,
            "cite_ok": cite_ok, "case_ok": case_ok, "tool_ok": tool_ok,
            "modality_ok": modality_ok, "passed": passed,
            "n_citations": len(citation_ids), "tools_used": sorted(used)}
