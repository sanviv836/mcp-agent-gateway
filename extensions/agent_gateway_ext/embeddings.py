"""Optional sentence-transformers embedding backend for HybridRetriever.

TF-IDF stays the dependency-free default. This module adds a real
sentence-transformers backend behind the same ``embed_fn`` interface
(``text -> list[float]``) so the two can be compared with the evaluation
harness before either is recommended. The heavy dependency (torch via
sentence-transformers) is imported lazily and is NOT in requirements.txt;
install it only if you want this backend:

    pip install -r requirements-embeddings.txt
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

from .evaluation import EvaluationHarness, GoldenCase
from .rag import Document, HybridRetriever

DEFAULT_MODEL = "all-MiniLM-L6-v2"

_INSTALL_HINT = (
    "sentence-transformers is not installed. Install the optional "
    "dependency with: pip install -r requirements-embeddings.txt "
    "(or pip install sentence-transformers). TF-IDF remains the "
    "dependency-free default and needs no install."
)


class SentenceTransformerEmbedder:
    """Callable embed_fn backed by a sentence-transformers model.

    ``model`` is injectable (any object with ``encode(texts)`` returning
    one vector per text) so tests can run without downloading weights.
    When ``model`` is None the named model is loaded lazily on first use,
    which downloads weights on first run.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, model=None) -> None:
        self.model_name = model_name
        self._model = model

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(_INSTALL_HINT) from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._load().encode(list(texts), normalize_embeddings=True)
        # encode() returns a numpy array for real models; tolist() also
        # works for plain nested lists via the fallback below.
        if hasattr(vectors, "tolist"):
            vectors = vectors.tolist()
        return [[float(x) for x in vector] for vector in vectors]

    def __call__(self, text: str) -> list[float]:
        return self.embed_batch([text])[0]


def make_sentence_transformer_embed_fn(
    model_name: str = DEFAULT_MODEL,
) -> SentenceTransformerEmbedder:
    """Factory returning an embed_fn for HybridRetriever(embed_fn=...)."""
    return SentenceTransformerEmbedder(model_name=model_name)


def compare_embedding_backends(
    documents: list[Document],
    cases: list[GoldenCase],
    backends: dict[str, Optional[Callable[[str], list[float]]]],
    k: int = 3,
) -> str:
    """Run the same golden cases through each backend; return Markdown.

    ``backends`` maps a display name to an embed_fn, or None for the
    TF-IDF default. Retrieval only: the "answer" is the formatted
    citation context, so groundedness reflects citation/overlap of the
    retrieved chunks, and the comparison metric that matters here is
    mean precision@k (plus latency). No backend is declared the winner
    by this function — read the table.
    """
    harness = EvaluationHarness(k=k)
    lines = [
        f"# Embedding backend comparison (k={k}, cases={len(cases)}, "
        f"documents={len(documents)})",
        "",
        "| Backend | Mean precision@k | Mean groundedness | Mean latency ms |",
        "|---|---|---|---|",
    ]
    for name, embed_fn in backends.items():
        retriever = HybridRetriever(embed_fn=embed_fn)
        retriever.index(documents)

        def system(query: str, _retriever=retriever) -> dict:
            chunks = _retriever.search(query, top_k=k)
            return {
                "answer": HybridRetriever.format_context(chunks),
                "retrieved_doc_ids": [c.doc_id for c in chunks],
                "source_texts": [c.text for c in chunks],
            }

        report = harness.run(cases, system)
        lines.append(
            f"| {name} | {report.mean_precision_at_k:.3f} | "
            f"{report.mean_groundedness:.3f} | {report.mean_latency_ms:.1f} |")
    return "\n".join(lines)
