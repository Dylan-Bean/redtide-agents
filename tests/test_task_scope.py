import unittest
from redtide.task_scope import infer_scope

class ScopeTests(unittest.TestCase):
    def test_general(self):
        self.assertEqual(infer_scope("为什么暴雨后一周容易发生赤潮？"), "general")
    def test_event(self):
        self.assertEqual(infer_scope("为什么2023年发生赤潮？"), "event")
    def test_observation(self):
        self.assertEqual(infer_scope("分析", images=[{}]), "observation")
    def test_forecast(self):
        self.assertEqual(infer_scope("预测未来风险"), "forecast")
    def test_override(self):
        self.assertEqual(infer_scope("为什么赤潮", requested="event"), "event")
