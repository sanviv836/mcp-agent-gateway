"""Human-in-the-loop approval gate for high-risk tool calls + audit log."""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


_HIGH_RISK_KEYWORDS = ("refund", "payment", "delete", "transfer", "admin_",
                       "reset", "grant", "revoke", "send_email", "wire")
_MEDIUM_RISK_KEYWORDS = ("update", "create", "write", "export", "share")


def classify_tool_risk(tool_name: str, arguments: Optional[dict] = None) -> RiskLevel:
    name = tool_name.lower()
    args = arguments or {}
    amount = args.get("amount")
    if isinstance(amount, (int, float)) and amount >= 500:
        return RiskLevel.HIGH
    if any(k in name for k in _HIGH_RISK_KEYWORDS):
        return RiskLevel.HIGH
    if any(k in name for k in _MEDIUM_RISK_KEYWORDS):
        return RiskLevel.MEDIUM
    return RiskLevel.LOW


@dataclass
class ApprovalRequest:
    request_id: str
    tool_name: str
    arguments: dict
    risk: RiskLevel
    status: str = "pending"  # pending | approved | rejected | auto_approved
    requested_by: str = "agent"
    decided_by: Optional[str] = None
    created_at: float = field(default_factory=time.time)


class AuditLog:
    """Append-only audit trail; optionally mirrored to a JSONL file."""

    def __init__(self, path: Optional[str] = None) -> None:
        self.path = Path(path) if path else None
        self.entries: list[dict] = []

    def record(self, event: str, **fields) -> dict:
        entry = {"event": event, "ts": time.time(), **fields}
        self.entries.append(entry)
        if self.path:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
        return entry


class ApprovalGate:
    """High-risk tool calls pause for human approval; low-risk auto-approve.
    Every decision is written to the audit log."""

    def __init__(self, audit_log: Optional[AuditLog] = None,
                 require_approval_at: RiskLevel = RiskLevel.HIGH) -> None:
        self.audit = audit_log or AuditLog()
        self.require_approval_at = require_approval_at
        self.requests: dict[str, ApprovalRequest] = {}

    def _needs_approval(self, risk: RiskLevel) -> bool:
        order = [RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH]
        return order.index(risk) >= order.index(self.require_approval_at)

    def submit(self, tool_name: str, arguments: Optional[dict] = None,
               requested_by: str = "agent") -> ApprovalRequest:
        arguments = arguments or {}
        risk = classify_tool_risk(tool_name, arguments)
        request = ApprovalRequest(
            request_id=f"apr_{uuid.uuid4().hex[:12]}",
            tool_name=tool_name, arguments=arguments, risk=risk,
            requested_by=requested_by)
        if not self._needs_approval(risk):
            request.status = "auto_approved"
        self.requests[request.request_id] = request
        self.audit.record("approval_submitted", request_id=request.request_id,
                          tool=tool_name, risk=risk.value, status=request.status)
        return request

    def decide(self, request_id: str, approve: bool, decided_by: str) -> ApprovalRequest:
        request = self.requests[request_id]
        if request.status != "pending":
            raise ValueError(f"request {request_id} already {request.status}")
        request.status = "approved" if approve else "rejected"
        request.decided_by = decided_by
        self.audit.record("approval_decided", request_id=request_id,
                          tool=request.tool_name, status=request.status,
                          decided_by=decided_by)
        return request

    def pending(self) -> list[ApprovalRequest]:
        return [r for r in self.requests.values() if r.status == "pending"]

    def is_executable(self, request_id: str) -> bool:
        return self.requests[request_id].status in ("approved", "auto_approved")
