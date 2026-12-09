import unittest
from unittest.mock import patch
from redtide import config as cfg
from redtide.kb import KnowledgeBase
from redtide.citation import check_report

class PortfolioRegressionTests(unittest.TestCase):
    def test_bm25_never_calls_dense(self):
        kb = KnowledgeBase()
        with patch.object(kb, "_vector_ranking", side_effect=AssertionError("dense called")):
            self.assertTrue(kb.search("赤潮 营养盐", mode="bm25"))

    def test_run_scoped_citations(self):
        state = {"evidence": [{"doc": {"id": "KB001", "abstract": "径流带来营养盐"}}]}
        self.assertTrue(check_report("径流带来营养盐[KB001]。", state)["provenance_ok"])
        self.assertFalse(check_report("径流[KB002]。", state)["provenance_ok"])
        self.assertFalse(check_report("图像[IMG1]。", state)["provenance_ok"])
        self.assertEqual(check_report("径流[KB001]。", state)["semantic_status"], "not_verified")

    def test_audit_failure_is_not_passed(self):
        from redtide import multi_agent
        class StubKB:
            def search(self, query, top_k=3):
                return [{"id": "KB001", "title": "赤潮", "abstract": "营养盐"}]
            def stats(self):
                return {"entries": 1}
        original = multi_agent.llm.chat
        def fake(messages, **kwargs):
            if "证据审计智能体" in messages[0]["content"]:
                raise RuntimeError("test failure")
            return original(messages, **kwargs)
        with patch.object(cfg.LLM, "provider", "mock"), patch.object(multi_agent.llm, "chat", side_effect=fake):
            state = multi_agent.run("赤潮", StubKB())["state"]
        self.assertFalse(state["ready"])
        self.assertEqual(state["audit_status"], "error")
        self.assertIn("暂定报告", state["report"])

    def test_exhausted_audit_remains_insufficient(self):
        from redtide import multi_agent
        import json
        class StubKB:
            def search(self, query, top_k=3):
                return [{"id": "KB001", "title": "赤潮", "abstract": "营养盐"}]
        original = multi_agent.llm.chat
        def fake(messages, **kwargs):
            if "证据审计智能体" in messages[0]["content"]:
                return multi_agent.llm.LLMResponse(content=json.dumps({
                    "ready": False, "missing_evidence": ["缺失证据"], "send_to": "physical"}))
            return original(messages, **kwargs)
        with patch.object(cfg.LLM, "provider", "mock"), patch.object(cfg.ORCHESTRATOR, "critic_allow_return", True), patch.object(multi_agent.llm, "chat", side_effect=fake):
            state = multi_agent.run("赤潮", StubKB())["state"]
        self.assertEqual(state["round"], 2)
        self.assertEqual(state["audit_status"], "insufficient")
        self.assertFalse(state["ready"])
