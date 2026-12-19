"""Compare TF-IDF vs sentence-transformers retrieval on golden cases.

TF-IDF always runs (dependency-free). The sentence-transformers backend
runs only if the optional dependency is installed
(pip install -r requirements-embeddings.txt); its first run downloads
model weights. Small hand-written corpus: this shows the comparison
method, it is not a benchmark claim.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "extensions"))

from agent_gateway_ext.embeddings import (  # noqa: E402
    DEFAULT_MODEL,
    SentenceTransformerEmbedder,
    compare_embedding_backends,
)
from agent_gateway_ext.evaluation import GoldenCase  # noqa: E402
from agent_gateway_ext.rag import Document  # noqa: E402

DOCUMENTS = [
    Document("refund-policy",
             "Refunds are issued to the original payment method within "
             "30 days of approval."),
    Document("password-help",
             "Reset your password from the login page using the email "
             "link, which expires after one hour."),
    Document("shipping-info",
             "Standard shipping takes three to five business days; "
             "express delivery arrives the next business day."),
    Document("warranty",
             "Every device includes a two-year warranty covering "
             "manufacturing defects and battery failure."),
    Document("account-billing",
             "Invoices are generated monthly and charged to the card on "
             "file; update billing details in account settings."),
]

CASES = [
    GoldenCase("refund-timeline", "refund timeline", {"refund-policy"}),
    GoldenCase("money-back", "how do I get my money back", {"refund-policy"}),
    GoldenCase("forgot-login", "I forgot my login details", {"password-help"}),
    GoldenCase("parcel-arrival", "when will my parcel arrive", {"shipping-info"}),
    GoldenCase("broken-device", "my device battery stopped working",
               {"warranty"}),
    GoldenCase("monthly-charge", "why was my card charged this month",
               {"account-billing"}),
]


def main() -> None:
    backends = {"TF-IDF (default)": None}
    embedder = SentenceTransformerEmbedder()
    try:
        embedder("warm up")  # loads model; raises ImportError if absent
    except ImportError as exc:
        print(f"Skipping sentence-transformers backend: {exc}\n")
    else:
        backends[f"sentence-transformers ({DEFAULT_MODEL})"] = embedder
    print(compare_embedding_backends(DOCUMENTS, CASES, backends, k=1))


if __name__ == "__main__":
    main()
