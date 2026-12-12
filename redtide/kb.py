"""Domain knowledge base: dense FAISS search + BM25, fused for hybrid retrieval.

The corpus ships as 40 built-in Chinese teaching entries on red tide
(knowledge/corpus.jsonl, compiled from public domain knowledge — replace the
file with your own corpus in any language and the index rebuilds itself).

Index invalidation: a content-addressed index binds the embedding model, aliases and a content
hash of the corpus; if either changes the index rebuilds automatically —
this avoids the classic accident of querying new vectors against an old index.

Retrieval modes (config.RETRIEVAL.mode):
  hybrid  dense + BM25 fused with Reciprocal Rank Fusion (default)
  vector  dense only
  bm25    lexical only
"""
import hashlib
import os
from pathlib import Path
import tempfile
from .lexicon import document_aliases, expand, concepts, LEXICON
import json

import numpy as np

try:
    import faiss
except ImportError:      # fall back to numpy search if faiss is missing
    faiss = None

from .config import KB_CORPUS, KB_DIR, RETRIEVAL
from .embeddings import Embedder
from .retrieval import BM25, rrf_fuse



def load_corpus(path=KB_CORPUS) -> list[dict]:
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            entries.append(json.loads(line))
    return entries


class KnowledgeBase:
    def __init__(self, provider: str = "local", *, corpus=None, enrich=True):
        self.provider = provider
        self.embedder = Embedder(provider)
        self.corpus = Path(corpus or KB_CORPUS)
        self.entries = load_corpus(self.corpus)
        self.enrich = enrich
        key = self.corpus.read_bytes() + self.embedder.identity.encode() + (LEXICON.encode() if enrich else b"")
        self.key = hashlib.sha256(key).hexdigest()
        self.index_file = KB_DIR / (self.key + ".npz")
        self._topics = [{g[0] for g in concepts(e["title"] + " " + " ".join(e["keywords"]))}
                        for e in self.entries] if enrich else []
        self._index = None  # faiss.IndexFlatIP, built lazily
        self._bm25 = None

    def _entry_text(self, entry: dict) -> str:
        aliases = document_aliases(entry) if self.enrich else ""
        return (f"{entry['title']}。{entry['abstract']} "
                f"关键词：{'、'.join(entry['keywords'])}" + (" " + aliases if aliases else ""))

    def _ensure_bm25(self) -> BM25:
        if self._bm25 is None:
            self._bm25 = BM25([self._entry_text(e) for e in self.entries])
        return self._bm25

    # ---- build / load ----

    def ensure(self):
        """Load the index if it exists and matches; rebuild otherwise."""
        if RETRIEVAL.mode.lower() == "bm25":
            self._ensure_bm25()
            return
        self._ensure_dense()

    def _ensure_dense(self):
        if self.index_file.exists():
            try:
                with np.load(self.index_file, allow_pickle=False) as data:
                    matrix = data["vecs"]
                    if (str(data["key"]) == self.key and matrix.ndim == 2
                            and len(matrix) == len(self.entries) and np.isfinite(matrix).all()):
                        self._matrix = matrix
                        return
            except (OSError, KeyError, ValueError):
                pass
        self.build()

    def build(self):
        KB_DIR.mkdir(parents=True, exist_ok=True)
        texts = [self._entry_text(e) for e in self.entries]
        vecs = self.embedder.embed_documents(texts)
        with tempfile.NamedTemporaryFile(dir=KB_DIR, delete=False) as f:
            np.savez(f, vecs=vecs, key=self.key)
        os.replace(f.name, self.index_file)
        self._index = None
        self._matrix = vecs

    @property
    def matrix(self):
        if getattr(self, "_matrix", None) is None:
            self._ensure_dense()
        return self._matrix

    # ---- search ----

    def _faiss_search(self, qvec: np.ndarray, top_k: int):
        import faiss
        if self._index is None:
            self._index = faiss.IndexFlatIP(self.matrix.shape[1])
            self._index.add(self.matrix)
        scores, ids = self._index.search(qvec[None, :], top_k)
        return scores[0].tolist(), ids[0].tolist()

    def _numpy_search(self, qvec: np.ndarray, top_k: int):
        sims = self.matrix @ qvec
        ids = np.argsort(-sims)[:top_k]
        return sims[ids].tolist(), ids.tolist()

    def _vector_ranking(self, query: str, n: int) -> tuple[list[int], list[float]]:
        qvec = self.embedder.embed_query(query)
        fn = self._faiss_search if faiss is not None else self._numpy_search
        scores, ids = fn(qvec, min(n, len(self.entries)))
        pairs = [(int(i), float(s)) for s, i in zip(scores, ids) if i >= 0]
        return [i for i, _ in pairs], [s for _, s in pairs]

    def search(self, query: str, top_k: int = 3, mode: str | None = None) -> list[dict]:
        """Return the top-k entries under the configured retrieval mode."""
        mode = (mode or RETRIEVAL.mode or "hybrid").lower()
        n = min(len(self.entries), max(top_k * 4, top_k))
        if mode not in ("vector", "dense", "bm25", "hybrid"):
            raise ValueError(f"unknown retrieval mode: {mode}")
        if not self.entries or top_k <= 0:
            return []
        original = query
        if self.enrich:
            query = expand(query)
        vec_ids, vec_scores = ([], []) if mode == "bm25" else self._vector_ranking(query, n)
        vec_score = {i: s for i, s in zip(vec_ids, vec_scores)}

        if mode == "vector" or mode == "dense":
            order = vec_ids[:top_k]
            detail = {i: {"vector_score": round(vec_score.get(i, 0.0), 4)} for i in order}
        else:
            bm_scores = self._ensure_bm25().scores(query)
            bm_ids = sorted(range(len(bm_scores)), key=lambda i: -bm_scores[i])[:n]
            if mode == "bm25":
                order = bm_ids[:top_k]
                detail = {i: {"bm25_score": round(bm_scores[i], 4)} for i in order}
            else:  # hybrid
                fused = rrf_fuse([vec_ids, bm_ids])
                # Rerank using matched topic coverage of titles and keywords.
                topics = {g[0] for g in concepts(original)} - {"赤潮", "营养盐"} if self.enrich else set()
                if topics:
                    for i in fused:
                        fused[i] += 0.009 * len(topics & self._topics[i]) / len(topics)
                order = sorted(fused, key=lambda i: -fused[i])[:top_k]
                detail = {i: {"fused_score": round(fused[i], 5),
                              "vector_score": round(vec_score.get(i, 0.0), 4),
                              "bm25_score": round(bm_scores[i], 4)} for i in order}

        out = []
        for i in order:
            e = self.entries[int(i)]
            out.append({"id": e["id"], "title": e["title"], "abstract": e["abstract"],
                        "keywords": e["keywords"], "category": e["category"],
                        **{k: e[k] for k in ("source_url", "license", "authors", "year", "source_type") if k in e},
                        **detail[i]})
        return out

    def stats(self) -> dict:
        by_cat: dict = {}
        for e in self.entries:
            by_cat[e["category"]] = by_cat.get(e["category"], 0) + 1
        return {"entries": len(self.entries), "categories": by_cat,
                "embedding": self.provider, "embedding_model": self.embedder.model_id, "enriched": self.enrich, "retrieval_mode": RETRIEVAL.mode}
