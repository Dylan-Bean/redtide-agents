"""Regression coverage for two distinct failure boundaries: graph and query."""
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from unittest.mock import patch

from redtide import config, multi_agent as graph
from redtide.kb import KnowledgeBase
from eval.retrieval_eval import evaluate, QUERIES


class ResumeTests(unittest.TestCase):
    def test_graph_interrupt_during_causal(self):
        original = graph._ask_expert
        visits = []

        def interrupt(role, *args):
            visits.append(role)
            if role == "causal" and visits.count(role) == 1:
                raise RuntimeError("worker stopped")
            return original(role, *args)

        with tempfile.TemporaryDirectory() as folder, patch.dict(
            os.environ, {"REDTIDE_CHECKPOINT_DIR": folder}
        ), patch.object(config.LLM, "provider", "mock"), patch.object(
            config.RETRIEVAL, "mode", "bm25"
        ), patch.object(graph, "_ask_expert", side_effect=interrupt):
            kb = KnowledgeBase()
            with self.assertRaisesRegex(RuntimeError, "worker stopped"):
                graph.run("今天海湾变红", kb, checkpoint_id="demo", task_scope="observation")
            with self.assertRaisesRegex(ValueError, "changed"):
                graph.run("另一问题", kb, checkpoint_id="demo", resume=True)
            result = graph.run("今天海湾变红", kb, checkpoint_id="demo", resume=True)
            self.assertTrue(result["state"]["report"])
            self.assertEqual(result["state"]["task_scope"], "observation")
            self.assertEqual(visits.count("physical"), 1)
            self.assertEqual(visits.count("ecological"), 1)
            self.assertEqual(visits.count("causal"), 2)
            self.assertTrue(any(e["action"] == "resume" for e in result["trace"].events))
            self.assertTrue(any(e["agent"] == "physical" for e in result["trace"].events))
            again = graph.run("今天海湾变红", kb, checkpoint_id="demo", resume=True)
            self.assertEqual(result["trace_path"], again["trace_path"])
            self.assertEqual(visits.count("causal"), 2)

    def test_90_queries_interrupted_after_45(self):
        questions = [json.loads(line) for line in QUERIES.read_text(encoding="utf8").splitlines()
                     if line.strip()][:90]
        kb = KnowledgeBase()
        original = kb.search
        calls = 0

        def stop(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 46:
                raise RuntimeError("interrupted")
            return original(*args, **kwargs)

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "resume.db")
            with closing(sqlite3.connect(path)) as db, patch.object(kb, "search", side_effect=stop):
                db.execute("CREATE TABLE queries(key TEXT PRIMARY KEY, result TEXT)")
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    evaluate(kb, questions, "bm25", 5, journal=db)
            with closing(sqlite3.connect(path)) as db, patch.object(kb, "search", wraps=original) as search:
                resumed = evaluate(kb, questions, "bm25", 5, journal=db)
                self.assertEqual(resumed["resumed_queries"], 45)
                self.assertEqual(search.call_count, 45)
            fresh = evaluate(kb, questions, "bm25", 5)
            self.assertEqual(resumed["per_query"], fresh["per_query"])
