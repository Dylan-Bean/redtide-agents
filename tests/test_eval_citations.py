import unittest

from eval.judge import judge_task


class CitationRegressionTests(unittest.TestCase):
    def test_report_requires_real_corpus_ids(self):
        task = {"key_points": ["runoff"], "must_cite": True}
        cases = [
            ("known ID", " [KB001]", True),
            ("unknown ID", " [KB999]", False),
            ("mixed IDs", " [KB001] [KB999]", False),
            ("missing ID", "", False),
        ]
        for label, citations, expected in cases:
            with self.subTest(label=label):
                verdict = judge_task(task, "runoff" + citations)
                self.assertEqual(verdict["score"], 1.0)
                self.assertEqual(verdict["passed"], expected)

    def test_optional_citation_may_be_omitted_but_not_fabricated(self):
        task = {"key_points": ["runoff"], "must_cite": False}
        self.assertTrue(judge_task(task, "runoff")["passed"])
        self.assertFalse(judge_task(task, "runoff [KB999]")["passed"])

    def test_numbers_match_across_writings(self):
        task = {"key_points": ["254206", "50000", "120000"], "must_cite": False}
        report = ("峰值达 254,206 cells/L；阈值 5 × 10⁴，实测 1.2×10^5 cells/L，"
                  "约 8.8×10⁶ 与 2.5×10 的写法不应干扰匹配")
        verdict = judge_task(task, report)
        self.assertEqual(verdict["misses"], [])
        self.assertEqual(verdict["score"], 1.0)
