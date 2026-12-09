"""Function-calling tools: the model decides when to call them.

Design rules:
1. Schemas are plain JSON Schema; descriptions are written for the model,
   because they are the only documentation it reads.
2. Execution never raises: errors are returned as JSON and fed back to the
   model, so the agent can retry or change strategy.
3. Numbers come from deterministic tools (`check_warning_threshold`,
   `analyze_timeseries`) rather than model arithmetic.
4. Domain output stays Chinese to match the Chinese corpus and tasks.
"""
from __future__ import annotations

import json

from .cases import CaseBase
from .config import RETRIEVAL
from .series import analyze_series

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "kb_search",
            "description": "Hybrid (dense + BM25) search over the red-tide mechanism knowledge "
                           "base. Returns entries with id, title, abstract and keywords. "
                           "Search for evidence before making domain claims.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string",
                              "description": "Domain query, e.g. 暴雨 径流 营养盐 层化"},
                    "top_k": {"type": "integer",
                              "description": "Number of entries to return "
                                             f"(default {RETRIEVAL.top_k})",
                              "default": RETRIEVAL.top_k},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "kb_stats",
            "description": "Knowledge-base statistics: entry count and category distribution. "
                           "Use it to describe evidence coverage.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_warning_threshold",
            "description": "Compare a measured cell density (cells/L) with the public "
                           "warning-threshold table for a species. Returns the matched species, "
                           "threshold, ratio and response level. Never do this arithmetic yourself.",
            "parameters": {
                "type": "object",
                "properties": {
                    "species": {"type": "string",
                                "description": "Species name, e.g. 夜光藻, 亚历山大藻, 米氏凯伦藻"},
                    "cell_density": {"type": "number",
                                     "description": "Measured cell density in cells/L"},
                },
                "required": ["species", "cell_density"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_timeseries",
            "description": "Analyse a monitoring CSV time series (date in the first column). "
                           "Computes peak date/value, linear trend, Mann-Kendall tau, one "
                           "changepoint, monthly means and optional threshold exceedance. "
                           "Use it for any question about measured temporal data.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string",
                             "description": "CSV path under data/, e.g. "
                                            "data/real/sccoos_scripps_2023_2024.csv"},
                    "value_column": {"type": "string",
                                     "description": "Column to analyse, e.g. Avg_Chloro"},
                    "threshold": {"type": "number",
                                  "description": "Optional threshold; exceedance is reported"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "case_search",
            "description": "Search documented red-tide events (official marine disaster "
                           "bulletins) by keyword, year, sea area or species. Returns event "
                           "date, area, species, affected area and source. Cite results as "
                           "[CASE###].",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Free-text query"},
                    "year": {"type": "integer", "description": "Event year, e.g. 2023"},
                    "sea_area": {"type": "string", "description": "Sea area or province, e.g. 东海, 浙江"},
                    "species": {"type": "string", "description": "Species substring, e.g. 夜光藻"},
                    "top_k": {"type": "integer", "description": "Default 5", "default": 5},
                },
            },
        },
    },
]

# Teaching-example thresholds (cells/L); magnitudes follow public industry
# standards — species keys stay Chinese to match the corpus and eval tasks
WARNING_THRESHOLDS = {
    "夜光藻": 3e4,       # non-toxic, lenient threshold
    "亚历山大藻": 1e3,   # produces PSP (paralytic shellfish poison) — strict
    "米氏凯伦藻": 1e3,   # hemolytic toxin, severe fish kills
    "东海原甲藻": 1e4,
    "中肋骨条藻": 5e4,   # diatom, partly valuable as feed — lenient
    "链状裸甲藻": 1e3,   # PSP producer
}
DEFAULT_THRESHOLD = 1e4

TOOL_NAMES = [t["function"]["name"] for t in TOOLS_SCHEMA]


def _match_threshold(species: str) -> tuple[str, float]:
    for name, th in WARNING_THRESHOLDS.items():
        if name in species or species in name:
            return name, th
    return species + "(未收录，用默认)", DEFAULT_THRESHOLD


def tools_for_role(role: str, include_cases: bool = True) -> list[dict]:
    """Each domain expert gets only the tools relevant to its job."""
    allowed = {
        "physical": {"kb_search", "kb_stats"},
        "ecological": {"kb_search", "kb_stats", "check_warning_threshold",
                       "analyze_timeseries", "case_search"},
        "causal": {"kb_search", "kb_stats", "case_search"},
    }.get(role, {"kb_search", "kb_stats"})
    if not include_cases:
        allowed = allowed - {"case_search"}
    return [t for t in TOOLS_SCHEMA if t["function"]["name"] in allowed]


def make_executor(kb, cases: CaseBase | None = None):
    """Factory: inject the knowledge base and case base into the executor."""
    case_base = cases or CaseBase()

    def execute_tool(name: str, args: dict) -> str:
        try:
            if name == "kb_search":
                top_k = int(args.get("top_k") or RETRIEVAL.top_k)
                docs = kb.search(args["query"], top_k)
                return json.dumps(docs, ensure_ascii=False, indent=1)

            if name == "kb_stats":
                return json.dumps(kb.stats(), ensure_ascii=False, indent=1)

            if name == "check_warning_threshold":
                sp = str(args["species"])
                dens = float(args["cell_density"])
                matched, th = _match_threshold(sp)
                ratio = dens / th
                level = ("未超阈" if ratio < 1
                         else ("超阈-关注级" if ratio < 10 else "超阈-应急级"))
                return json.dumps({
                    "species_matched": matched, "threshold_cells_per_L": th,
                    "measured_cells_per_L": dens, "exceed_ratio": round(ratio, 2),
                    "verdict": level,
                    "note": "Teaching-example thresholds; real response must follow current regulations",
                }, ensure_ascii=False, indent=1)

            if name == "analyze_timeseries":
                obs = analyze_series(
                    args["path"],
                    value_column=args.get("value_column"),
                    threshold=float(args["threshold"]) if args.get("threshold") is not None else None,
                )
                return json.dumps(obs, ensure_ascii=False, indent=1)

            if name == "case_search":
                hits = case_base.search(
                    query=args.get("query", ""),
                    year=int(args["year"]) if args.get("year") is not None else None,
                    sea_area=args.get("sea_area", ""),
                    species=args.get("species", ""),
                    top_k=int(args.get("top_k", 5)),
                )
                return json.dumps(hits, ensure_ascii=False, indent=1)

            return json.dumps({"error": f"unknown tool {name}"}, ensure_ascii=False)

        except Exception as exc:  # tools never raise — errors go back to the model
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)

    return execute_tool
