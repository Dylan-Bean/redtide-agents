"""Batch evaluation runner for the multi-agent system.

Examples (from the repo root):
    python eval/run_eval.py --suite core --limit 3 --workers 2 --tag smoke
    python eval/run_eval.py --suite core,threshold,multimodal,timeseries,real_cases --workers 4
    python eval/run_eval.py --suite all --workers 4 --tag full

Outputs stay local under eval/output/<tag>/:
    results.jsonl   one record per task (scores, tools, tokens, latency, report)
    summary.json    aggregate metrics
    report.md       human-readable summary

Nothing in eval/output is committed (see .gitignore).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from redtide import config as cfg            # noqa: E402
from redtide import multi_agent, vision      # noqa: E402
from redtide.cases import CaseBase           # noqa: E402
from redtide.kb import KnowledgeBase         # noqa: E402
from redtide.series import analyze_series    # noqa: E402
from redtide.trace import Trace              # noqa: E402

from attribute import attribute_task         # noqa: E402
from judge import load_tasks, judge_task     # noqa: E402

TASKS_DIR = Path(__file__).parent / "tasks"
DEFAULT_SUITES = ["core", "threshold", "multimodal", "timeseries", "real_cases"]
VISION_LOCK = threading.Lock()


def discover_suites() -> list[str]:
    return sorted(p.stem for p in TASKS_DIR.glob("*.jsonl"))


def load_suite(name: str) -> list[dict]:
    path = TASKS_DIR / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(path)
    tasks = load_tasks(path)
    for task in tasks:
        task.setdefault("suite", name)
    return tasks


def prepare_evidence(task: dict) -> tuple[list, list]:
    images, series = [], []
    if task.get("image"):
        with VISION_LOCK:
            images = [vision.analyze_image(task["image"])]
    if task.get("series"):
        images_or_series = analyze_series(
            task["series"],
            value_column=task.get("value_column"),
            threshold=task.get("threshold"),
        )
        series = [images_or_series]
    return images, series


def run_one(task: dict, kb, cases: CaseBase, tag: str) -> dict:
    started = time.time()
    images, series = prepare_evidence(task)
    trace = Trace(task["question"], tag=f"{tag}-{task['id']}")
    try:
        res = multi_agent.run(task["question"], kb, trace=trace, tag=f"{tag}-{task['id']}",
                              image_observations=images, timeseries_observations=series,
                              cases=cases)
        state = res["state"]
        report = state.get("report", "")
        error = state.get("error", "")
    except Exception as exc:                     # one task must not kill the batch
        state, report = {"error": str(exc)}, ""
        error = str(exc)
    judged = judge_task(task, report, trace)
    judged["_report"] = report
    attr = attribute_task(task, judged, trace)
    return {
        "task_id": task["id"], "suite": task.get("suite"), "category": task.get("category"),
        "question": task["question"],
        "score": judged["score"], "passed": judged["passed"],
        "cite_ok": judged["cite_ok"], "tool_ok": judged["tool_ok"],
        "modality_ok": judged["modality_ok"], "case_ok": judged["case_ok"],
        "misses": judged["misses"], "hits": judged["hits"],
        "tools_used": judged["tools_used"], "n_citations": judged["n_citations"],
        "failure_category": attr["category"],
        "rounds": state.get("round", 0),
        "n_evidence": len(state.get("evidence", [])),
        "n_cases": len(state.get("cases", [])),
        "tokens": trace.total_tokens,
        "latency_s": round(time.time() - started, 1),
        "error": error,
        "trace_path": str(trace.save()),
        "report": report,
    }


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
             f"- total tokens: {summary['overall']['total_tokens']:,}", "",
             "## By suite", "", "| suite | tasks | passed | rate | avg score | avg latency (s) |",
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all",
                    help="comma-separated suite names, or all")
    ap.add_argument("--limit", type=int, default=0, help="limit tasks per suite (0 = all)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--ids", default="", help="comma-separated task ids to run (e.g. T13,RC05)")
    ap.add_argument("--no-return", action="store_true", help="disable audit send-back")
    args = ap.parse_args()

    cfg.ORCHESTRATOR.critic_allow_return = not args.no_return
    available = discover_suites()
    suites = available if args.suite == "all" else [s.strip() for s in args.suite.split(",") if s.strip()]
    for suite in suites:
        if suite not in available:
            raise SystemExit(f"unknown suite {suite!r}; available: {available}")

    tasks = []
    for suite in suites:
        part = load_suite(suite)
        if args.limit:
            part = part[:args.limit]
        tasks.extend(part)

    if args.ids:
        wanted = {x.strip() for x in args.ids.split(",") if x.strip()}
        tasks = [task for task in tasks if task["id"] in wanted]
        missing = wanted - {task["id"] for task in tasks}
        if missing:
            raise SystemExit(f"unknown task ids: {sorted(missing)}")

    tag = args.tag or time.strftime("%Y%m%d_%H%M%S")
    outdir = Path(__file__).parent / "output" / tag
    outdir.mkdir(parents=True, exist_ok=True)
    results_path = outdir / "results.jsonl"
    results_path.write_text("", encoding="utf-8")

    kb = KnowledgeBase(provider=cfg.RETRIEVAL.embedding_provider)
    kb.ensure()
    kb.search("预热", 1)          # build FAISS + BM25 once, before worker threads
    cases = CaseBase()
    cases.search(query="赤潮", top_k=1)

    print(f"suites={suites} tasks={len(tasks)} workers={args.workers} "
          f"provider={multi_agent.llm.detect_provider()} retrieval={cfg.RETRIEVAL.mode}")
    rows, done, lock = [], 0, threading.Lock()
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(run_one, task, kb, cases, tag): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            try:
                row = future.result()
            except Exception as exc:             # defensive: run_one already catches
                row = {"task_id": task["id"], "suite": task.get("suite"),
                       "passed": False, "score": 0.0, "failure_category": "no_report",
                       "error": str(exc), "latency_s": 0, "tokens": 0,
                       "report": "", "misses": []}
            with lock:
                done += 1
                rows.append(row)
                with open(results_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                flag = "✓" if row["passed"] else f"✗({row['failure_category']})"
                print(f"[{done}/{len(tasks)}] {row['task_id']} {flag} "
                      f"score={row['score']} {row['latency_s']}s "
                      f"tokens={row['tokens']}", flush=True)

    summary = summarize(rows)
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    write_report(summary, outdir)
    overall = summary["overall"]
    print("\n" + "=" * 60)
    print(f"passed {overall['passed']}/{overall['tasks']} = {overall['pass_rate']:.1%}  "
          f"avg_score={overall['avg_score']:.2f}  "
          f"wall={time.time() - t0:.0f}s  tokens={overall['total_tokens']}")
    print(f"results: {results_path}")
    print(f"summary: {outdir / 'summary.json'}")


if __name__ == "__main__":
    main()
