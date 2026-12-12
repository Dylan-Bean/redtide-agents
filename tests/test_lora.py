import os
import unittest
from unittest.mock import patch

from redtide import adapter
from scripts.lora_router import TRAIN, TEST, rows, fit


class RouterAdapterTest(unittest.TestCase):
    def test_disabled_without_optional_dependencies(self):
        with patch.dict(os.environ, {"REDTIDE_ROUTER_ADAPTER": ""}), patch.object(adapter, "_load") as load:
            self.assertIsNone(adapter.predict("是什么原因？"))
            load.assert_not_called()

    def test_unavailable_model_returns_control(self):
        with patch.dict(os.environ, {"REDTIDE_ROUTER_ADAPTER": "missing"}), patch.object(
                adapter, "_load", side_effect=OSError("missing model")):
            with self.assertLogs(adapter.__name__, level="WARNING"):
                self.assertIsNone(adapter.predict("Why?"))

    def test_development_split(self):
        self.assertEqual((len(rows(TRAIN)), len(rows(TEST))), (48, 16))
        self.assertEqual(len({q for q, _ in rows(TRAIN) + rows(TEST)}), 64)
        for corpus in (TRAIN, TEST):
            for name in adapter.SCOPES:
                self.assertEqual(sum(q.isascii() for q in corpus[name]), len(corpus[name]) // 2)

    def test_synthetic_optimizer_and_disable(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Optional router training environment required")
        with torch.random.fork_rng(devices=[]):
            original = torch.get_num_threads()
            self.addCleanup(torch.set_num_threads, original)
            torch.set_num_threads(2)
            torch.manual_seed(42)
            h, base = torch.eye(4).repeat(8, 1), torch.zeros((32, 4))
            y = torch.arange(4).repeat(8)
            a, b = fit(h, base, y)
            result = adapter.adapted(h, base, a, b)
            self.assertTrue(torch.equal(result.argmax(1), y))
            self.assertTrue(torch.allclose(result, base + h @ (b @ a).T))
            self.assertTrue(torch.equal(adapter.adapted(h, base, a, b * 0), base))
            self.assertTrue(torch.equal(base, torch.zeros_like(base)))
