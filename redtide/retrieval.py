"""Lexical retrieval and rank fusion for the hybrid knowledge-base search.

Dense embeddings capture paraphrase; BM25 captures exact domain terms
(species names, gene names, numeric standards) that dense vectors sometimes
blur. The two ranked lists are fused with Reciprocal Rank Fusion (RRF), which
needs no score calibration between the two very different scales.

Chinese tokenisation here is dependency-free: unigrams + character bigrams.
That is deliberately simple and reproducible — for production, swap in jieba
or a domain tokenizer without changing the fusion layer.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_CJK = re.compile(r"[一-鿿]")
_LATIN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    text = (text or "").lower()
    latin = _LATIN.findall(text)
    cjk = _CJK.findall(text)
    bigrams = ["".join(pair) for pair in zip(cjk, cjk[1:])]
    return latin + cjk + bigrams


class BM25:
    """Okapi BM25 over a small in-memory corpus (no external dependency)."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(d)) for d in documents]
        self.n_docs = len(self.docs)
        self.doc_len = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        df: Counter = Counter()
        for doc in self.docs:
            df.update(doc.keys())
        self.idf = {
            term: math.log(1 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for doc, dl in zip(self.docs, self.doc_len):
            score = 0.0
            denom_norm = self.k1 * (1 - self.b + self.b * dl / (self.avg_len or 1))
            for term in terms:
                freq = doc.get(term)
                if not freq:
                    continue
                score += self.idf.get(term, 0.0) * freq * (self.k1 + 1) / (freq + denom_norm)
            out.append(score)
        return out


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion: score(doc) = Σ 1 / (k + rank)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return fused
