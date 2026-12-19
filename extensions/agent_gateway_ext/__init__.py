"""MCP Agent Gateway extensions: evaluation, guardrails, RAG, HITL, observability."""
from .guardrails import GuardrailEngine, GuardrailResult, redact_pii, detect_prompt_injection
from .rag import HybridRetriever, Document, chunk_text
from .embeddings import (
    SentenceTransformerEmbedder,
    compare_embedding_backends,
    make_sentence_transformer_embed_fn,
)
from .evaluation import GoldenCase, EvaluationHarness, precision_at_k, groundedness_score
from .judge import JudgeCase, compare_groundedness_judges
from .hitl import ApprovalGate, AuditLog, RiskLevel, classify_tool_risk
from .observability import Tracer, MetricsCollector

__all__ = [
    "GuardrailEngine", "GuardrailResult", "redact_pii", "detect_prompt_injection",
    "HybridRetriever", "Document", "chunk_text",
    "SentenceTransformerEmbedder", "compare_embedding_backends",
    "make_sentence_transformer_embed_fn",
    "GoldenCase", "EvaluationHarness", "precision_at_k", "groundedness_score",
    "JudgeCase", "compare_groundedness_judges",
    "ApprovalGate", "AuditLog", "RiskLevel", "classify_tool_risk",
    "Tracer", "MetricsCollector",
]
