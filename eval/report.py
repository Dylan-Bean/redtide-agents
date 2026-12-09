"""Merge evaluation batches into one benchmark summary.

The benchmark can be run in several batches (for example the five main suites
in one batch and the adversarial suite in another). This tool concatenates
their results and writes one results.jsonl / summary.json / report.md. When a
task id occurs in more than one batch, the batch named last wins.

Usage (from the repo root):
    python eval/report.py --tag benchmark_v1 full_v1 adv_v1

Output: eval/output/<tag>/ — local only, never committed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from summary import load_results, summarize, write_report   # noqa: E402

OUT = Path(__file__).resolve().parent / "output"


def merge(runs: list[str]) -> list[dict]:
    merged, order = {}, []
    for run in runs:
        for row in load_results(OUT / run / "results.jsonl"):
            if row["task_id"] not in merged:
                order.append(row["task_id"])
            merged[row["task_id"]] = row
    return [merged[task_id] for task_id in order]


def batch_config(run: str) -> dict | None:
    """The config block a batch recorded, if it recorded one."""
    path = OUT / run / "summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("config")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run names under eval/output; later batches win")
    ap.add_argument("--tag", required=True, help="output directory name: eval/output/<tag>")
    args = ap.parse_args()
    if args.tag in args.runs:
        raise SystemExit("--tag must differ from the input runs")

    rows = merge(args.runs)
    outdir = OUT / args.tag
    outdir.mkdir(parents=True, exist_ok=True)
    results_path = outdir / "results.jsonl"
    with open(results_path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = summarize(rows)
    summary["config"] = {
        "merged_from": args.runs,
        "batch_configs": {run: batch_config(run) for run in args.runs},
    }
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    write_report(summary, outdir)

    overall = summary["overall"]
    print(f"merged {len(args.runs)} batches: {len(rows)} tasks")
    print(f"passed {overall['passed']}/{overall['tasks']} = {overall['pass_rate']:.1%}  "
          f"avg_score={overall['avg_score']:.2f}  tokens={overall['total_tokens']}")
    print(f"results: {results_path}")
    print(f"summary: {outdir / 'summary.json'}")


if __name__ == "__main__":
    main()
