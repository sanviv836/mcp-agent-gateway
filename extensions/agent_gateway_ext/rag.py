"""RAG module: chunking, TF-IDF vector retrieval, BM25, hybrid fusion, citations.

Embeddings interface: any callable text -> list[float] can be injected;
the default is a dependency-free TF-IDF vectorizer so the project runs
anywhere. For a sentence-transformers backend see embeddings.py
(SentenceTransformerEmbedder) and pass it as embed_fn.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Optional

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    if chunk_size <= 0 or overlap >= chunk_size:
        raise ValueError("require 0 <= overlap < chunk_size")
    words = text.split()
    if not words:
        return []
    step = chunk_size - overlap
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), step)]


@dataclass
class Document:
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    doc_id: str
    chunk_index: int
    text: str
    score: float

    @property
    def citation(self) -> str:
        return f"[{self.doc_id}:{self.chunk_index}]"


class HybridRetriever:
    """Hybrid BM25 + TF-IDF cosine retrieval with reciprocal-rank fusion."""

    def __init__(self, chunk_size: int = 120, overlap: int = 20,
                 embed_fn: Optional[Callable[[str], list[float]]] = None) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.embed_fn = embed_fn
        self.chunks: list[RetrievedChunk] = []
        self._tf: list[Counter] = []
        self._df: Counter = Counter()
        self._avg_len = 0.0
        self._vectors: list[list[float]] = []

    def index(self, documents: list[Document]) -> int:
        self.chunks, self._tf, self._df, self._vectors = [], [], Counter(), []
        for doc in documents:
            for i, piece in enumerate(chunk_text(doc.text, self.chunk_size, self.overlap)):
                self.chunks.append(RetrievedChunk(doc.doc_id, i, piece, 0.0))
                counts = Counter(tokenize(piece))
                self._tf.append(counts)
                self._df.update(counts.keys())
        n = len(self.chunks)
        self._avg_len = (sum(sum(c.values()) for c in self._tf) / n) if n else 0.0
        if self.embed_fn:
            texts = [c.text for c in self.chunks]
            embed_batch = getattr(self.embed_fn, "embed_batch", None)
            if callable(embed_batch):
                self._vectors = embed_batch(texts)
            else:
                self._vectors = [self.embed_fn(t) for t in texts]
            dims = {len(v) for v in self._vectors}
            if len(dims) > 1:
                raise ValueError(
                    f"embed_fn returned inconsistent dimensions: {sorted(dims)}")
        return n

    def _idf(self, term: str) -> float:
        n = len(self.chunks)
        return math.log(1 + (n - self._df[term] + 0.5) / (self._df[term] + 0.5))

    def _bm25_scores(self, query_terms: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
        scores = []
        for counts in self._tf:
            length = sum(counts.values()) or 1
            score = 0.0
            for term in query_terms:
                tf = counts.get(term, 0)
                if tf:
                    score += self._idf(term) * tf * (k1 + 1) / (
                        tf + k1 * (1 - b + b * length / (self._avg_len or 1)))
            scores.append(score)
        return scores

    def _vector_scores(self, query: str, query_terms: list[str]) -> list[float]:
        if self.embed_fn and self._vectors:
            # Pass the original query text, not tokenized terms: semantic
            # embedding models use word order and casing cues that
            # tokenization would strip.
            qv = self.embed_fn(query)
            if len(qv) != len(self._vectors[0]):
                raise ValueError(
                    f"embed_fn query dimension {len(qv)} does not match "
                    f"indexed dimension {len(self._vectors[0])}")
            return [self._cosine(qv, v) for v in self._vectors]
        q_counts = Counter(query_terms)
        q_vec = {t: c * self._idf(t) for t, c in q_counts.items() if self._df[t]}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        scores = []
        for counts in self._tf:
            dot = sum(q_vec[t] * counts.get(t, 0) * self._idf(t) for t in q_vec)
            d_norm = math.sqrt(sum((c * self._idf(t)) ** 2 for t, c in counts.items())) or 1.0
            scores.append(dot / (q_norm * d_norm))
        return scores

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1.0
        nb = math.sqrt(sum(y * y for y in b)) or 1.0
        return dot / (na * nb)

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if not self.chunks:
            return []
        terms = tokenize(query)
        fused: dict[int, float] = {}
        for scores in (self._bm25_scores(terms), self._vector_scores(query, terms)):
            ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
            for rank, idx in enumerate(ranked):
                if scores[idx] > 0:
                    fused[idx] = fused.get(idx, 0.0) + 1.0 / (60 + rank + 1)
        best = sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]
        return [RetrievedChunk(self.chunks[i].doc_id, self.chunks[i].chunk_index,
                                self.chunks[i].text, round(score, 6))
                for i, score in best]

    @staticmethod
    def format_context(chunks: list[RetrievedChunk]) -> str:
        """Context block with inline citations the model can reference."""
        return "\n\n".join(f"{c.citation} {c.text}" for c in chunks)
