"""Retrieval quality evaluation: dense vs BM25 vs hybrid (RRF).

Usage (repo root):
    python eval/retrieval_eval.py                 # all three modes, top_k=5
    python eval/retrieval_eval.py --top-k 3
    python eval/retrieval_eval.py --resume      # recover completed queries from the prior run

Metrics:
  Recall@k  fraction of queries whose gold entry appears in the top k
  MRR       mean reciprocal rank of the first gold entry

Output stays local under eval/output/retrieval/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from redtide.config import RETRIEVAL          # noqa: E402
from redtide.kb import KnowledgeBase         # noqa: E402

QUERIES = Path(__file__).parent / "retrieval_queries.jsonl"


def evaluate(kb: KnowledgeBase, queries: list[dict], mode: str, top_k: int, *,
             journal=None, signature="") -> dict:
    per_query = []
    reused = 0
    started = time.perf_counter()
    for item in queries:
        if journal is not None:
            key = json.dumps([signature, mode, top_k, item], sort_keys=True)
            prior = journal.execute("SELECT result FROM queries WHERE key=?", (key,)).fetchone()
            if prior:
                per_query.append(json.loads(prior[0]))
                reused += 1
                continue
        gold = set(item["gold"])
        results = kb.search(item["query"], top_k=top_k, mode=mode)
        ids = [r["id"] for r in results]
        first = next((i for i, doc_id in enumerate(ids) if doc_id in gold), None)
        per_query.append({"id": item["id"], "mode": mode, "group": item.get("group", "all"),
                          "gold": sorted(gold), "returned": ids,
                          "first_rank": None if first is None else first + 1})
        if journal is not None:
            with journal:
                journal.execute("INSERT OR REPLACE INTO queries VALUES (?,?)",
                                (key, json.dumps(per_query[-1])))

    def metrics(subset: list[dict]) -> dict:
        n = len(subset)
        if not n:
            return {"n": 0, "recall_at_1": 0.0, "recall_at_3": 0.0,
                    "recall_at_k": 0.0, "mrr": 0.0}
        r1 = sum(1 for q in subset if q["first_rank"] is not None and q["first_rank"] <= 1) / n
        r3 = sum(1 for q in subset if q["first_rank"] is not None and q["first_rank"] <= 3) / n
        rk = sum(1 for q in subset if q["first_rank"] is not None) / n
        rr = sum(0.0 if q["first_rank"] is None else 1.0 / q["first_rank"] for q in subset) / n
        return {"n": n, "recall_at_1": round(r1, 3), "recall_at_3": round(r3, 3),
                "recall_at_k": round(rk, 3), "mrr": round(rr, 3)}

    return {
        "mode": mode,
        "resumed_queries": reused,
        "elapsed_s": round(time.perf_counter() - started, 4),
        "top_k": top_k,
        "overall": metrics(per_query),
        "by_group": {g: metrics([q for q in per_query if q["group"] == g])
                     for g in sorted({q["group"] for q in per_query})},
        "per_query": per_query,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--modes", default="vector,bm25,hybrid")
    ap.add_argument("--resume", action="store_true", help="reuse completed retrieval queries for matching inputs")
    args = ap.parse_args()

    queries = [json.loads(line) for line in QUERIES.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    kb = KnowledgeBase(provider=RETRIEVAL.embedding_provider)
    # Each mode warms only its own path; BM25 does not download embeddings.

    outdir = Path(__file__).parent / "output" / "retrieval"
    outdir.mkdir(parents=True, exist_ok=True)

    # The signature includes the actual active corpus and retrieval implementation.
    digest = hashlib.sha256(json.dumps([kb.key, RETRIEVAL.embedding_provider],
                                       sort_keys=True).encode())
    for name in ("embeddings.py", "kb.py", "retrieval.py"):
        digest.update((ROOT / "redtide" / name).read_bytes())
    with closing(sqlite3.connect(outdir / "queries.sqlite3")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS queries(key TEXT PRIMARY KEY,result TEXT)")
        if not args.resume:
            with db:
                db.execute("DELETE FROM queries")
        run_modes(args, kb, queries, outdir, db, digest.hexdigest())


def run_modes(args, kb, queries, outdir, db, signature):
    rows = []
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        kb.search("预热", top_k=1, mode=mode)
        result = evaluate(kb, queries, mode, args.top_k, journal=db, signature=signature)
        print(f"{mode}: resumed {result['resumed_queries']}/{len(queries)}")
        rows.append(result)
        o = result["overall"]
        print(f"{mode:8s} overall  Recall@1={o['recall_at_1']:.1%}  "
              f"Recall@3={o['recall_at_3']:.1%}  Recall@{args.top_k}={o['recall_at_k']:.1%}  "
              f"MRR={o['mrr']:.3f}")
        for group, g in result["by_group"].items():
            print(f"           {group:10s} n={g['n']:2d}  R@1={g['recall_at_1']:.1%}  "
                  f"R@3={g['recall_at_3']:.1%}  MRR={g['mrr']:.3f}")

    payload = {"embedding_provider": RETRIEVAL.embedding_provider, "queries": len(queries), "top_k": args.top_k, "results": rows}
    (outdir / "retrieval_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written: {outdir / 'retrieval_summary.json'}")


if __name__ == "__main__":
    main()
