"""Real-event evidence: documented red-tide cases from official bulletins.

The case file is deliberately separate from the teaching corpus: these are
observed events (date, sea area, species, area), not textbook mechanism
statements. Agents can retrieve them with the `case_search` tool, and the
report cites them as [CASE###] — a second, independent evidence channel.
"""
from __future__ import annotations

import json
from pathlib import Path

from .retrieval import BM25

ROOT = Path(__file__).resolve().parent.parent
CASES_FILE = ROOT / "knowledge" / "cases.jsonl"


def load_cases(path: Path = CASES_FILE) -> list[dict]:
    if not Path(path).exists():
        return []
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


class CaseBase:
    def __init__(self, path: Path = CASES_FILE):
        self.entries = load_cases(path)
        self._bm25 = None

    def _text(self, case: dict) -> str:
        species = "、".join(case.get("species", []))
        return (f"{case.get('year', '')} {case.get('date', '')} {case.get('sea_area', '')} "
                f"{case.get('province', '')} {species} {case.get('summary', '')}")

    def search(self, query: str = "", year: int | None = None,
               sea_area: str = "", species: str = "", top_k: int = 5) -> list[dict]:
        candidates = []
        for case in self.entries:
            if year is not None and int(case.get("year", 0)) != int(year):
                continue
            if sea_area and sea_area not in (case.get("sea_area", "") + case.get("province", "") + case.get("summary", "")):
                continue
            if species and species not in (case.get("summary", "") + "、".join(case.get("species", []))):
                continue
            candidates.append(case)
        if not candidates:
            return []
        if query:
            bm25 = BM25([self._text(c) for c in candidates])
            scores = bm25.scores(query)
            order = sorted(range(len(candidates)), key=lambda i: -scores[i])
        else:
            order = list(range(len(candidates)))
        out = []
        for i in order[:top_k]:
            out.append(dict(candidates[i]))
        return out

    def stats(self) -> dict:
        years: dict = {}
        for case in self.entries:
            years[str(case.get("year"))] = years.get(str(case.get("year")), 0) + 1
        return {"cases": len(self.entries), "by_year": years}
