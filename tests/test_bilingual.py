import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import numpy as np

from redtide.kb import KnowledgeBase
from redtide.lexicon import concepts, expand
from redtide.embeddings import Embedder


class BilingualTests(unittest.TestCase):
    def test_aliases_and_boundaries(self):
        self.assertIn("叶绿素", expand("Chl-a"))
        self.assertIn("溶解氧", expand("DO"))
        self.assertNotIn("溶解氧", expand("How do you monitor water quality?"))
        self.assertIn("remote sensing", expand("遥感"))
        self.assertFalse(concepts("habanero"))

    def test_embedding_identity_and_cache(self):
        with patch.dict(os.environ, {"RT_EMBED_MODEL": "first"}):
            one = Embedder()
        with patch.dict(os.environ, {"RT_EMBED_MODEL": "second"}):
            two = Embedder()
        self.assertNotEqual(one._cache_path(), two._cache_path())

    def test_content_bound_index(self):
        with TemporaryDirectory() as tmp, patch("redtide.kb.KB_DIR", Path(tmp)):
            kb = KnowledgeBase()
            raw = KnowledgeBase(enrich=False)
            self.assertNotEqual(raw.index_file, kb.index_file)
            with patch.object(kb.embedder, "embed_documents", return_value=np.ones((len(kb.entries), 2))):
                kb.build()
            loaded = KnowledgeBase()
            with patch.object(loaded, "build", side_effect=AssertionError("cache miss")):
                self.assertEqual(loaded.matrix.shape, (len(kb.entries), 2))

    def test_aliases_do_not_mutate_source(self):
        kb = KnowledgeBase()
        hit = kb.search("ocean upwelling", mode="bm25")[0]
        source = next(e for e in kb.entries if e["id"] == hit["id"])
        self.assertEqual(hit["abstract"], source["abstract"])
        self.assertEqual(hit["keywords"], source["keywords"])
