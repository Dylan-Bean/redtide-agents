"""Tests for the evidence layer: tools, time series, cases, citation rules."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))


class StubKB:
    def search(self, query, top_k=4):
        return [{"id": "KB001", "title": "t", "abstract": "a", "keywords": [], "category": "c"}]

    def stats(self):
        return {"entries": 1}


class EvidenceTests(unittest.TestCase):
    def test_threshold_tool(self):
        from redtide.tools import make_executor
        out = json.loads(make_executor(StubKB())(
            "check_warning_threshold", {"species": "夜光藻", "cell_density": 50000}))
        self.assertEqual(out["threshold_cells_per_L"], 30000)
        self.assertEqual(out["verdict"], "超阈-关注级")

    def test_series_peak_and_trend(self):
        from redtide.series import analyze_series
        obs = analyze_series("data/real/sccoos_scripps_2023_2024.csv",
                             value_column="Avg_Chloro")
        self.assertEqual(obs["max"]["date"], "2023-04-17")
        self.assertAlmostEqual(obs["max"]["value"], 128.39, places=2)
        self.assertIn(obs["trend"]["direction"], ("up", "down", "flat"))
        self.assertTrue(obs["changepoint"])

    def test_case_search_real_event(self):
        from redtide.cases import CaseBase
        cases = CaseBase()
        hits = cases.search(year=2023, top_k=10)
        ids = {c["id"] for c in hits}
        self.assertIn("CASE2023-A", ids)
        self.assertTrue(any("46" in c["summary"] for c in hits))

    def test_case_citation_accepted(self):
        from eval.judge import judge_task
        task = {"key_points": ["46"], "must_cite": True, "needs_case": True}
        verdict = judge_task(task, "2023 年共发现赤潮 46 次 [CASE2023-A]")
        self.assertTrue(verdict["cite_ok"])
        self.assertTrue(verdict["case_ok"])
        self.assertTrue(verdict["passed"])

    def test_bm25_prefers_exact_term(self):
        from redtide.retrieval import BM25
        docs = ["夜光藻无毒但可致缺氧", "亚历山大藻产生麻痹性贝毒 PSP", "水体分层与赤潮"]
        bm = BM25(docs)
        scores = bm.scores("PSP 麻痹性贝毒")
        self.assertEqual(scores.index(max(scores)), 1)


if __name__ == "__main__":
    unittest.main()
