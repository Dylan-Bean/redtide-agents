import unittest
from unittest.mock import patch
from redtide import workflow, config as cfg
from redtide.kb import KnowledgeBase

class WorkflowTests(unittest.TestCase):
    def test_direct_general(self):
        with patch.object(cfg.LLM,"provider","mock"), patch.object(cfg.RETRIEVAL,"mode","bm25"):
            state = workflow.run("为什么暴雨容易导致赤潮？",KnowledgeBase())["state"]
        self.assertEqual(state["workflow"],"direct")
        self.assertEqual(state["audit_status"],"not_run")
        self.assertTrue(state["report"])
        self.assertFalse(state["citation_check"]["unknown_ids"])
    def test_event_uses_graph(self):
        with patch.object(cfg.LLM,"provider","mock"), patch.object(cfg.RETRIEVAL,"mode","bm25"):
            state = workflow.run("2023年赤潮事件",KnowledgeBase())["state"]
        self.assertEqual(state["workflow"],"multi")

    def test_sighting_is_not_verified_by_background_sources(self):
        with patch.object(cfg.LLM,"provider","mock"), patch.object(cfg.RETRIEVAL,"mode","bm25"):
            result = workflow.run("Why is the bay red today?", KnowledgeBase())
        state = result["state"]
        self.assertEqual(state["task_scope"], "event")
        self.assertEqual(state["audit_status"], "insufficient")
        self.assertFalse(state["agent_notes"]["audit"]["ready"])
        self.assertIn("证据缺口", state["report"])
        self.assertEqual(state["round"], 1)

    def test_bilingual_routing(self):
        self.assertEqual(workflow.infer_scope("How can runoff promote blooms?"), "general")
        self.assertEqual(workflow.infer_scope("Will the bay turn red tomorrow?"), "forecast")
