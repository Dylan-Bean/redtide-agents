"""Generate unverified bilingual query candidates, never new evidence."""
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from redtide import llm
from redtide.kb import load_corpus
from redtide.parsing import extract_json

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--output", default=ROOT / "knowledge/query_candidates.jsonl", type=Path)
    args = p.parse_args()
    if llm.detect_provider() == "mock":
        p.error("requires an explicitly configured real LLM")
    if args.output.resolve() in {(ROOT / "knowledge/corpus.jsonl").resolve(), (ROOT / "knowledge/expanded.jsonl").resolve()}:
        p.error("query candidates must not overwrite evidence")
    with args.output.open("w", encoding="utf-8") as f:
        for row in load_corpus()[:max(0, args.limit)]:
            result = llm.chat([{"role":"system","content":"Generate four bilingual retrieval questions about the supplied document. Return JSON array of question strings only. Do not invent facts or answers."},
                               {"role":"user","content":json.dumps({"title":row["title"],"abstract":row["abstract"]},ensure_ascii=False)}], temperature=0.3)
            questions = extract_json(result.content)
            if not isinstance(questions,list):
                continue
            for q in questions:
                if isinstance(q,str) and q.strip():
                    f.write(json.dumps({"question":q.strip(),"candidate_source_id":row["id"],"status":"synthetic_unreviewed"},ensure_ascii=False)+"\n")
if __name__ == "__main__":
    main()
