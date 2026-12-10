import unittest
from unittest.mock import patch
from redtide import config as cfg
from redtide.kb import KnowledgeBase
from redtide.citation import check_report

class ReliabilityRegressionTests(unittest.TestCase):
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

    def test_context_pack_valid_and_bounded(self):
        import json
        from redtide.context import pack
        value = pack([{"a": "x" * 200}, {"b": "short"}], 100)
        self.assertLessEqual(len(value), 100)
        self.assertEqual(json.loads(value)["omitted"], 1)

    def test_local_memory_opt_in(self):
        import tempfile
        from pathlib import Path
        from redtide.memory import SessionMemory
        with tempfile.TemporaryDirectory() as directory:
            m = SessionMemory("test", Path(directory))
            self.assertEqual(m.load(), [])
            m.append({"question": "test", "report": "report"})
            self.assertEqual(m.load()[0]["question"], "test")
            m.clear()
            self.assertEqual(m.load(), [])
            with self.assertRaises(ValueError):
                SessionMemory("../bad", Path(directory))

    def test_unlisted_tool_not_executed(self):
        from redtide import llm
        from redtide.loop import run_tool_loop
        responses = [llm.LLMResponse(tool_calls=[llm.ToolCall(id="1", name="bad", arguments={})]), llm.LLMResponse(content="done")]
        with patch.object(llm, "chat", side_effect=responses):
            _, results = run_tool_loop([], [], lambda *_: self.fail("unauthorized call"))
        self.assertEqual(results[0]["error"], "tool_not_allowed")

    def test_mock_claim_review_disabled(self):
        from redtide.claim_review import review_claims
        with patch.object(cfg.LLM, "provider", "mock"):
            self.assertEqual(review_claims("x [KB001]", {})["status"], "unavailable_in_mock")

    def test_single_agent_smoke(self):
        from redtide.single_agent import run
        with patch.object(cfg.LLM, "provider", "mock"), patch.object(cfg.RETRIEVAL, "mode", "bm25"):
            result = run("为什么暴雨后一周容易发生赤潮？", KnowledgeBase())
        self.assertTrue(result["state"].get("report"))
        self.assertTrue(result["trace"].tool_calls)
        self.assertGreater(result["trace"].total_tokens, 0)
        self.assertTrue(result["state"]["citation_check"]["provenance_ok"])

    def test_multi_agent_mock_citations_from_retrieval(self):
        from redtide.multi_agent import run
        with patch.object(cfg.LLM, "provider", "mock"), patch.object(cfg.RETRIEVAL, "mode", "bm25"):
            result = run("为什么暴雨后一周容易发生赤潮？", KnowledgeBase())
        self.assertTrue(result["state"]["citation_check"]["provenance_ok"])
