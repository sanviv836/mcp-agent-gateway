"""Tests for the optional sentence-transformers embedding backend.

A fake model (concept vectors, no downloads) stands in for the real
sentence-transformers model, so the suite stays dependency-free.
"""
import sys

import pytest

from agent_gateway_ext.embeddings import (
    SentenceTransformerEmbedder,
    compare_embedding_backends,
    make_sentence_transformer_embed_fn,
)
from agent_gateway_ext.evaluation import GoldenCase
from agent_gateway_ext.rag import Document, HybridRetriever

_CONCEPTS = [
    ("refund", "money back", "reimbursement"),
    ("password", "login", "sign in"),
    ("shipping", "delivery", "parcel"),
]


class FakeModel:
    """encode() stand-in: one dimension per concept, keyword-matched."""

    def __init__(self):
        self.encode_calls = 0

    def encode(self, texts, normalize_embeddings=True):
        self.encode_calls += 1
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append([
                1.0 if any(word in lowered for word in concept) else 0.0
                for concept in _CONCEPTS
            ])
        return vectors


DOCS = [
    Document("refund-policy", "Refunds are issued within 30 days of approval."),
    Document("password-help", "Reset your password from the login page."),
    Document("shipping-info", "Shipping takes three business days."),
]


def test_embedder_callable_and_batch():
    embedder = SentenceTransformerEmbedder(model=FakeModel())
    assert embedder("refund please") == [1.0, 0.0, 0.0]
    assert embedder.embed_batch(["login help", "parcel tracking"]) == [
        [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    assert embedder.embed_batch([]) == []


def test_factory_sets_model_name():
    embedder = make_sentence_transformer_embed_fn("some-model")
    assert isinstance(embedder, SentenceTransformerEmbedder)
    assert embedder.model_name == "some-model"


def test_missing_package_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    embedder = SentenceTransformerEmbedder()
    with pytest.raises(ImportError, match="requirements-embeddings"):
        embedder("hello")


def test_semantic_match_without_keyword_overlap():
    # "money back" shares no tokens with the refund document, so BM25 and
    # TF-IDF score it zero; only the embedding backend can surface it.
    retriever = HybridRetriever(embed_fn=SentenceTransformerEmbedder(model=FakeModel()))
    retriever.index(DOCS)
    results = retriever.search("how do I get my money back", top_k=1)
    assert [r.doc_id for r in results] == ["refund-policy"]

    tfidf_only = HybridRetriever()
    tfidf_only.index(DOCS)
    assert tfidf_only.search("how do I get my money back", top_k=1) == []


def test_index_uses_one_batch_call():
    model = FakeModel()
    retriever = HybridRetriever(embed_fn=SentenceTransformerEmbedder(model=model))
    retriever.index(DOCS)
    assert model.encode_calls == 1


def test_query_text_passed_verbatim_to_embed_fn():
    seen = []

    def recording_embed_fn(text):
        seen.append(text)
        return [1.0, 0.0]

    retriever = HybridRetriever(embed_fn=recording_embed_fn)
    retriever.index(DOCS)
    retriever.search("Refund, PLEASE!", top_k=1)
    assert seen[-1] == "Refund, PLEASE!"


def test_inconsistent_index_dimensions_rejected():
    def bad_embed_fn(text):
        return [1.0] if len(text) % 2 else [1.0, 0.0]

    retriever = HybridRetriever(embed_fn=bad_embed_fn)
    with pytest.raises(ValueError, match="inconsistent dimensions"):
        retriever.index([Document("a", "x"), Document("b", "yy")])


def test_query_dimension_mismatch_rejected():
    def embed_fn(text):
        return [1.0, 0.0, 0.0] if text == "QUERY" else [1.0, 0.0]

    retriever = HybridRetriever(embed_fn=embed_fn)
    retriever.index(DOCS)
    with pytest.raises(ValueError, match="does not match"):
        retriever.search("QUERY")


def test_compare_embedding_backends_reports_both():
    cases = [
        GoldenCase("refund", "refunds issued", {"refund-policy"}),
        GoldenCase("money-back", "how do I get my money back", {"refund-policy"}),
        GoldenCase("password", "password reset", {"password-help"}),
    ]
    markdown = compare_embedding_backends(
        DOCS, cases,
        {"TF-IDF (default)": None,
         "fake-embeddings": SentenceTransformerEmbedder(model=FakeModel())},
        k=1)
    assert "TF-IDF (default)" in markdown
    assert "fake-embeddings" in markdown
    # The semantic backend answers all three at k=1; TF-IDF misses the
    # no-keyword-overlap case, so its mean precision@1 is lower.
    assert "| fake-embeddings | 1.000 |" in markdown
    assert "| TF-IDF (default) | 0.667 |" in markdown
