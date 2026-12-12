import unittest
from unittest.mock import patch

from redtide import multi_agent as ma
from redtide.kb import KnowledgeBase
from redtide.trace import Trace


class EcologicalRepair(unittest.TestCase):
    def test_repair_and_exhaustion(self):
        question = "为什么暴雨后一周内容易发生赤潮？请给出机制链条。"
        messages = [{"role":"assistant", "content":'{"summary":'}]
        for raw, label in [('{"summary":"营养盐输入是一种可能机制"}', "repaired"),
                           ("invalid again", "fallback")]:
            trace = Trace(question)
            with self.subTest(label=label), patch.object(
                ma, "run_tool_loop", return_value=(messages, [])
            ), patch.object(ma.llm, "chat", return_value=ma.llm.LLMResponse(content=raw)) as repair:
                note, docs, cases = ma._ask_expert(
                    "ecological", {"question":question, "task_scope":"general"},
                    KnowledgeBase(), ma.CaseBase(), trace)
                repair.assert_called_once()
                self.assertEqual(note["source"], label)
                self.assertEqual((docs, cases), ([], []))
                self.assertIn("parse_error", [e["action"] for e in trace.events])
