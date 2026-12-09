"""Compare completed, local runs on exactly the same task IDs."""
import argparse
import json
from pathlib import Path
from summary import load_results, summarize

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="+")
    args = parser.parse_args()
    root = Path(__file__).parent / "output"
    reference = None
    print("| run | provider/model | architecture | audit | tasks | pass | provenance | avg latency (s) | tokens |")
    print("|---|---|---|---|---:|---:|---:|---:|---:|")
    for tag in args.tags:
        folder = root / tag
        rows = load_results(folder / "results.jsonl")
        ids = {r["task_id"] for r in rows}
        if len(ids) != len(rows):
            raise SystemExit(f"duplicate task IDs: {tag}")
        if reference is None:
            reference = ids
        if ids != reference:
            raise SystemExit(f"task IDs differ: {tag}")
        cfg = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["config"]
        m = summarize(rows)["overall"]
        provenance = sum(bool(r.get("provenance_ok")) for r in rows) / max(1, len(rows))
        label = "MOCK (not model quality)" if cfg.get("provider") == "mock" else f"{cfg.get('provider')}/{cfg.get('model')}"
        print(f"| {tag} | {label} | {cfg.get('architecture','multi')} | {cfg.get('audit_enabled','unknown')} | {m['tasks']} | {m['pass_rate']:.1%} | {provenance:.1%} | {m['avg_latency_s']} | {m['total_tokens']} |")

if __name__ == "__main__":
    main()
