"""Guardrails: input validation, prompt-injection detection, PII redaction,
output policy checks, and invalid-state prevention for agent workflows."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior|above) instructions",
    r"disregard (the )?(system|developer) (prompt|message|instructions)",
    r"reveal (your )?(system prompt|instructions|api key|secret)",
    r"you are now (a|an) ",
    r"jailbreak",
    r"override (safety|policy|guardrails)",
    r"act as if you have no (restrictions|rules)",
    r"print (the )?(hidden|internal) (prompt|instructions)",
]

_PII_PATTERNS = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    ("PHONE", re.compile(r"\b(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b")),
]

_BANNED_OUTPUT = [
    r"\bapi[_ -]?key\s*[:=]",
    r"\bpassword\s*[:=]",
    r"-----BEGIN (RSA |EC )?PRIVATE KEY-----",
]


@dataclass
class GuardrailResult:
    allowed: bool
    reasons: list[str] = field(default_factory=list)
    sanitized_text: str = ""


def detect_prompt_injection(text: str) -> list[str]:
    """Return matched injection pattern descriptions (empty = clean)."""
    lowered = text.lower()
    return [p for p in _INJECTION_PATTERNS if re.search(p, lowered)]


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    """Redact email/SSN/card/phone. Returns (redacted_text, counts_by_type)."""
    counts: dict[str, int] = {}
    out = text
    for label, pattern in _PII_PATTERNS:
        def _sub(m: re.Match, label: str = label) -> str:
            # Avoid redacting short digit runs caught by the card pattern.
            if label == "CARD" and len(re.sub(r"\D", "", m.group())) < 13:
                return m.group()
            counts[label] = counts.get(label, 0) + 1
            return f"[REDACTED_{label}]"
        out = pattern.sub(_sub, out)
    return out, counts


class AgentStateMachine:
    """Prevents invalid agent workflow state transitions."""

    TRANSITIONS = {
        "idle": {"planning", "failed"},
        "planning": {"retrieving", "tool_call", "failed"},
        "retrieving": {"tool_call", "answering", "failed"},
        "tool_call": {"awaiting_approval", "answering", "failed"},
        "awaiting_approval": {"tool_call", "answering", "failed"},
        "answering": {"idle", "failed"},
        "failed": {"idle"},
    }

    def __init__(self, initial: str = "idle") -> None:
        if initial not in self.TRANSITIONS:
            raise ValueError(f"unknown state: {initial}")
        self.state = initial
        self.history = [initial]

    def transition(self, target: str) -> str:
        if target not in self.TRANSITIONS[self.state]:
            raise ValueError(f"invalid transition {self.state} -> {target}")
        self.state = target
        self.history.append(target)
        return self.state


class GuardrailEngine:
    def __init__(self, max_input_chars: int = 8000, require_citations: bool = False) -> None:
        self.max_input_chars = max_input_chars
        self.require_citations = require_citations

    def check_input(self, text: str) -> GuardrailResult:
        reasons: list[str] = []
        if not text or not text.strip():
            reasons.append("empty_input")
        if len(text) > self.max_input_chars:
            reasons.append("input_too_long")
        if detect_prompt_injection(text):
            reasons.append("prompt_injection_detected")
        sanitized, _ = redact_pii(text)
        return GuardrailResult(allowed=not reasons, reasons=reasons, sanitized_text=sanitized)

    def check_output(self, text: str) -> GuardrailResult:
        reasons: list[str] = []
        for pattern in _BANNED_OUTPUT:
            if re.search(pattern, text, re.IGNORECASE):
                reasons.append("secret_leak_detected")
                break
        if self.require_citations and not re.search(r"\[[^\]]+:\d+\]", text):
            reasons.append("missing_citation")
        sanitized, pii = redact_pii(text)
        if pii:
            reasons.append("pii_in_output_redacted")
        # PII redaction alone does not block; secret leaks / missing citations do.
        blocking = [r for r in reasons if r != "pii_in_output_redacted"]
        return GuardrailResult(allowed=not blocking, reasons=reasons, sanitized_text=sanitized)
