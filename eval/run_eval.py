"""Batch evaluation runner for the multi-agent system.

Examples (from the repo root):
    python eval/run_eval.py --suite core --limit 3 --workers 2 --tag smoke
    python eval/run_eval.py --suite core,threshold,multimodal,timeseries,real_cases --workers 4
    python eval/run_eval.py --suite all --workers 4 --tag full

Outputs stay local under eval/output/<tag>/:
    results.jsonl   one record per task (scores, tools, tokens, latency, report)
    summary.json    aggregate metrics plus the config the batch ran under
    report.md       human-readable summary

Several batches can be merged into one benchmark summary with eval/report.py.
Nothing in eval/output is committed (see .gitignore).
"""
from __future__ import annotations

import argparse
import hashlib
import platform
import subprocess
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
from summary import summarize, write_report  # noqa: E402

TASKS_DIR = Path(__file__).parent / "tasks"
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


def run_one(task: dict, kb, cases: CaseBase, tag: str, audit_enabled=True, architecture="multi") -> dict:
    started = time.time()
    images, series = prepare_evidence(task)
    trace = Trace(task["question"], tag=f"{tag}-{task['id']}")
    try:
        if architecture == "single":
            from redtide.single_agent import run as run_single
            res = run_single(task["question"], kb, trace=trace, cases=cases,
                             image_observations=images, timeseries_observations=series)
        else:
            res = multi_agent.run(task["question"], kb, trace=trace, tag=f"{tag}-{task['id']}",
                                  image_observations=images, timeseries_observations=series,
                                  cases=cases, audit_enabled=audit_enabled)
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
        "audit_status": state.get("audit_status", "unknown"),
        "citation_check": state.get("citation_check", {}),
        "provenance_ok": state.get("citation_check", {}).get("provenance_ok", False),
        "prompt_tokens": sum(e.get("prompt_tokens", 0) for e in trace.events if e["action"] == "llm_response"),
        "completion_tokens": sum(e.get("completion_tokens", 0) for e in trace.events if e["action"] == "llm_response"),
        "n_evidence": len(state.get("evidence", [])),
        "n_cases": len(state.get("cases", [])),
        "tokens": trace.total_tokens,
        "latency_s": round(time.time() - started, 1),
        "error": error,
        "trace_path": str(trace.save()),
        "report": report,
    }


def run_config(suites: list[str], workers: int) -> dict:
    """The settings this batch ran under, stored next to its scores."""
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        revision = "unknown"
    datasets = [ROOT / "knowledge" / "corpus.jsonl", ROOT / "knowledge" / "cases.jsonl", ROOT / "data" / "real" / "sccoos_scripps_2023_2024.csv", *sorted(TASKS_DIR.glob("*.jsonl"))]
    return {
        "commit_sha": revision,
        "dataset_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in datasets},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "embedding_provider": cfg.RETRIEVAL.embedding_provider,
        "temperature": cfg.LLM.temperature,
        "provider": multi_agent.llm.detect_provider(),
        "model": multi_agent.llm.resolve_model(),
        "retrieval_mode": cfg.RETRIEVAL.mode,
        "kb_top_k": cfg.RETRIEVAL.top_k,
        "audit_send_back": bool(cfg.ORCHESTRATOR.critic_allow_return),
        "workers": workers,
        "suites": suites,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all",
                    help="comma-separated suite names, or all")
    ap.add_argument("--limit", type=int, default=0, help="limit tasks per suite (0 = all)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--ids", default="", help="comma-separated task ids to run (e.g. T13,RC05)")
    ap.add_argument("--no-return", action="store_true", help="disable audit send-back")
    ap.add_argument("--no-audit", action="store_true", help="skip audit node entirely")
    ap.add_argument("--architecture", choices=["single", "multi"], default="multi")
    ap.add_argument("--require-execution", action="store_true", help="exit nonzero on runtime errors or missing model responses (not quality threshold)")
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
        futures = {pool.submit(run_one, task, kb, cases, tag, not args.no_audit, args.architecture): task for task in tasks}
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
                if row.get("error"):
                    print(f"execution error {row['task_id']}: {row['error']}", flush=True)
                print(f"[{done}/{len(tasks)}] {row['task_id']} {flag} "
                      f"score={row['score']} {row['latency_s']}s "
                      f"tokens={row['tokens']}", flush=True)

    summary = summarize(rows)
    summary["config"] = run_config(suites, args.workers)
    summary["config"].update(architecture=args.architecture, audit_enabled=not args.no_audit and args.architecture == "multi",
                             mock=multi_agent.llm.detect_provider() == "mock")
    summary["overall"]["provenance_pass_rate"] = round(sum(bool(r.get("provenance_ok")) for r in rows) / max(1, len(rows)), 3)
    summary["overall"]["strict_pass_rate"] = round(sum(bool(r["passed"] and r.get("provenance_ok") and r.get("audit_status") not in ("error", "insufficient")) for r in rows) / max(1, len(rows)), 3)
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
    if args.require_execution and any(r.get("error") or not r.get("report") or not r.get("tokens") for r in rows):
        raise SystemExit("one or more tasks failed execution smoke checks")


if __name__ == "__main__":
    main()
