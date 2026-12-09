"""Aggregation of evaluation results — pure functions, no model imports.

Shared by the batch runner (eval/run_eval.py) and the merge tool
(eval/report.py), so one batch and a merged benchmark are summarised the
same way.
"""
from __future__ import annotations

import json
from pathlib import Path


def load_results(path: Path) -> list[dict]:
    """Read one results.jsonl; blank lines are tolerated."""
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def summarize(rows: list[dict]) -> dict:
    def block(subset: list[dict]) -> dict:
        n = len(subset)
        return {
            "tasks": n,
            "passed": sum(r["passed"] for r in subset),
            "pass_rate": round(sum(r["passed"] for r in subset) / n, 3) if n else 0.0,
            "avg_score": round(sum(r["score"] for r in subset) / n, 3) if n else 0.0,
            "avg_latency_s": round(sum(r["latency_s"] for r in subset) / n, 1) if n else 0.0,
            "total_tokens": sum(r["tokens"] for r in subset),
        }

    by_suite = {}
    for suite in sorted({r["suite"] for r in rows}):
        by_suite[suite] = block([r for r in rows if r["suite"] == suite])
    failures = {}
    for r in rows:
        if not r["passed"]:
            failures[r["failure_category"]] = failures.get(r["failure_category"], 0) + 1
    return {"overall": block(rows), "by_suite": by_suite, "failures": failures}


def write_report(summary: dict, outdir: Path) -> None:
    lines = ["# Evaluation summary", "",
             f"- tasks: **{summary['overall']['tasks']}**",
             f"- passed: **{summary['overall']['passed']}** "
             f"({summary['overall']['pass_rate']:.1%})",
             f"- avg score: {summary['overall']['avg_score']:.2f}",
             f"- avg latency: {summary['overall']['avg_latency_s']} s/task",
             f"- total tokens: {summary['overall']['total_tokens']:,}"]
    config = summary.get("config") or {}
    if config:
        lines += ["", "## Config", ""]
        for key, value in config.items():
            shown = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            lines.append(f"- {key}: `{shown}`")
    lines += ["", "## By suite", "", "| suite | tasks | passed | rate | avg score | avg latency (s) |",
              "|---|---|---|---|---|---|"]
    for suite, b in summary["by_suite"].items():
        lines.append(f"| {suite} | {b['tasks']} | {b['passed']} | {b['pass_rate']:.1%} | "
                     f"{b['avg_score']:.2f} | {b['avg_latency_s']} |")
    lines += ["", "## Failure attribution", ""]
    if summary["failures"]:
        for cat, n in sorted(summary["failures"].items(), key=lambda kv: -kv[1]):
            lines.append(f"- `{cat}`: {n}")
    else:
        lines.append("No failures.")
    (outdir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
