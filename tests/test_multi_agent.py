"""Unit tests for the multi-agent graph (mock provider, stub KB)."""
import json
import os
import unittest

os.environ.setdefault("LLM_PROVIDER", "mock")
os.environ.setdefault("CRITIC_ALLOW_RETURN", "true")

from redtide import config as cfg  # noqa: E402

cfg.ORCHESTRATOR.critic_allow_return = True


class StubKB:
    def search(self, query, top_k=3):
        return [{"id": "KB001", "title": "暴雨与赤潮", "abstract": "径流带来营养盐脉冲。",
                 "keywords": ["暴雨"], "score": 0.9}][:top_k]

    def stats(self):
        return {"entries": 1}


class MultiAgentTests(unittest.TestCase):
    def test_all_four_experts_run_and_report(self):
        from redtide import multi_agent
        res = multi_agent.run("为什么暴雨后一周内容易发生赤潮？", StubKB(),
                              image_observations=[{"modality": "image", "count": 3}])
        state = res["state"]
        self.assertGreaterEqual(set(state["agent_notes"]),
                                {"physical", "ecological", "causal", "audit"})
        self.assertTrue(state.get("report"))
        self.assertTrue(res["trace_path"])
        plans = [e for e in res["trace"].events if e["action"] == "plan"]
        self.assertEqual(plans[0]["next"], ["physical", "ecological"])

    def test_citation_style_is_normalized(self):
        from redtide.multi_agent import _normalize_citations
        text = "春季径流带来氮磷（KB001、KB019），事件见（CASE2023-01, CASE2022-10）。"
        self.assertEqual(_normalize_citations(text),
                         "春季径流带来氮磷[KB001][KB019]，事件见[CASE2023-01][CASE2022-10]。")
        self.assertEqual(_normalize_citations("已标注 [KB005] 的句子"), "已标注 [KB005] 的句子")

    def test_audit_send_back(self):
        from redtide import multi_agent
        orig = multi_agent.llm.chat
        calls = {"audit": 0}

        def fake(messages, tools=None, **kw):
            sysmsg = messages[0].get("content", "") if messages else ""
            if "证据审计智能体" in sysmsg:
                calls["audit"] += 1
                ready = calls["audit"] >= 2
                payload = {"per_hypothesis": [], "consistency_issues": [],
                           "ready": ready, "missing_evidence": [] if ready else ["补充层化证据"],
                           "send_to": "" if ready else "physical"}
                return multi_agent.llm.LLMResponse(
                    content=json.dumps(payload, ensure_ascii=False),
                    prompt_tokens=1, completion_tokens=1, provider="fake")
            return orig(messages, tools=tools, **kw)

        multi_agent.llm.chat = fake
        try:
            res = multi_agent.run("测试打回", StubKB())
        finally:
            multi_agent.llm.chat = orig
        self.assertEqual(calls["audit"], 2)
        self.assertEqual(res["state"]["round"], 2)


if __name__ == "__main__":
    unittest.main()
