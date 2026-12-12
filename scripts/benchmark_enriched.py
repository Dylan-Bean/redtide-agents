"""Bilingual retrieval retention plus reverse language topic probes."""
import json
import sys
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
from retrieval_eval import evaluate
from redtide.kb import KnowledgeBase
from redtide.lexicon import concepts


def main():
    output = ROOT / "eval/output/enrichment"
    output.mkdir(exist_ok=True, parents=True)
    qs = [json.loads(line) for fn in ("retrieval_queries.jsonl", "english.jsonl")
          for line in (ROOT / "eval" / fn).read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(qs) == 100
    for name in ("corpus", "expanded"):
        path = ROOT / "knowledge" / (name + ".jsonl")
        kb = KnowledgeBase(corpus=path)
        assert len({e["id"] for e in kb.entries}) == len(kb.entries) == (40 if name == "corpus" else 400)
        probes = []
        if name == "expanded":
            for topic in ("蓝藻", "亚历山大藻", "短凯伦藻", "叶绿素a", "甲藻", "遥感",
                          "拟菱形藻", "盐度", "富营养化", "机器学习", "浮游植物", "缺氧"):
                gold = [e["id"] for e in kb.entries if e["id"].startswith("KBLIT")
                        and any(g[0] == topic for g in concepts(e["title"]))]
                if gold:
                    probes.append({"query":topic + "相关研究", "id":topic, "gold":gold, "group":"zh_to_en_weak"})
        print(name, kb.stats(), hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
        for mode in ("bm25", "vector", "hybrid"):
            res = evaluate(kb, qs, mode, 5)
            print(name, mode, res["overall"], "EN", res["by_group"]["english"], "hard", res["by_group"]["hard"], flush=True)
            if probes:
                res["reverse"] = evaluate(kb, probes, mode, 5)
                print("Chinese query to English paper title weak labels", mode, res["reverse"]["overall"])
            (output / f"{name}-{mode}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf8")
        print("index", kb.index_file, kb.matrix.shape)


if __name__ == "__main__":
    main()
