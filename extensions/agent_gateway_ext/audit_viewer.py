"""Structured viewer for the HITL audit log (JSONL written by ``AuditLog``).

The audit file is append-only JSONL: one JSON object per line, e.g.
``approval_submitted`` (carries ``tool``, ``risk``, ``status``) and
``approval_decided`` (carries ``tool``, ``status``, ``decided_by``).

One wrinkle drives the design: decided entries do not repeat the risk
level, so filtering naively on ``risk`` would silently drop every human
decision. ``filter_entries`` therefore joins entries on ``request_id``,
taking the risk from the matching submitted entry. An entry whose risk
cannot be determined is excluded only when a risk filter is actually set.

Malformed lines fail loudly with their line number instead of being
skipped: in an audit trail, silently hiding a corrupt record is worse
than refusing to display the file.

Usage (from the repo root)::

    PYTHONPATH=extensions python -m agent_gateway_ext.audit_viewer audit.jsonl
    PYTHONPATH=extensions python -m agent_gateway_ext.audit_viewer audit.jsonl \
        --tool refund --risk high --decision rejected
    PYTHONPATH=extensions python -m agent_gateway_ext.audit_viewer audit.jsonl --json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional, Sequence

RISK_LEVELS = ("low", "medium", "high")
DECISIONS = ("pending", "approved", "rejected", "auto_approved")


def load_audit_entries(path: str | Path) -> list[dict]:
    """Read a JSONL audit file, raising ``ValueError`` on any bad line."""
    entries: list[dict] = []
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{lineno}: invalid JSON ({exc.msg})") from exc
            if not isinstance(entry, dict):
                raise ValueError(
                    f"{path}:{lineno}: expected a JSON object, "
                    f"got {type(entry).__name__}")
            entries.append(entry)
    return entries


def _risk_by_request(entries: Iterable[dict]) -> dict[str, str]:
    """Map request_id -> risk, from entries that carry both fields."""
    risks: dict[str, str] = {}
    for entry in entries:
        request_id, risk = entry.get("request_id"), entry.get("risk")
        if request_id and risk:
            risks[str(request_id)] = str(risk).lower()
    return risks


def entry_risk(entry: dict, risks: dict[str, str]) -> Optional[str]:
    """Risk for one entry: its own field, else joined via request_id."""
    if entry.get("risk"):
        return str(entry["risk"]).lower()
    request_id = entry.get("request_id")
    return risks.get(str(request_id)) if request_id else None


def filter_entries(entries: Sequence[dict], tool: Optional[str] = None,
                   risk: Optional[str] = None,
                   decision: Optional[str] = None,
                   event: Optional[str] = None) -> list[dict]:
    """Filter audit entries by tool, risk, decision (status), and event.

    ``tool`` is a case-insensitive substring match, so ``--tool refund``
    finds ``issue_refund``. ``risk``/``decision``/``event`` are exact
    (case-insensitive) matches and are validated against the values the
    HITL gate actually writes, so a typo errors instead of returning an
    empty result that looks like "nothing happened".
    """
    if risk is not None and risk.lower() not in RISK_LEVELS:
        raise ValueError(f"risk must be one of {RISK_LEVELS}, got {risk!r}")
    if decision is not None and decision.lower() not in DECISIONS:
        raise ValueError(
            f"decision must be one of {DECISIONS}, got {decision!r}")

    risks = _risk_by_request(entries)
    matched: list[dict] = []
    for entry in entries:
        if tool and tool.lower() not in str(entry.get("tool", "")).lower():
            continue
        if risk and entry_risk(entry, risks) != risk.lower():
            continue
        if decision and str(entry.get("status", "")).lower() != decision.lower():
            continue
        if event and str(entry.get("event", "")).lower() != event.lower():
            continue
        matched.append(entry)
    return matched


def summarize(entries: Sequence[dict]) -> dict[str, dict[str, int]]:
    """Counts by event, status, and (joined) risk, for a quick overview."""
    risks = _risk_by_request(entries)
    return {
        "by_event": dict(Counter(str(e.get("event", "?")) for e in entries)),
        "by_status": dict(Counter(str(e.get("status", "?")) for e in entries)),
        "by_risk": dict(Counter(entry_risk(e, risks) or "unknown"
                                for e in entries)),
    }


def format_entry(entry: dict, risks: Optional[dict[str, str]] = None) -> str:
    """One human-readable line per entry; missing fields show as ``-``."""
    ts = entry.get("ts")
    when = (datetime.fromtimestamp(ts, tz=timezone.utc)
            .strftime("%Y-%m-%dT%H:%M:%SZ")
            if isinstance(ts, (int, float)) else "-")
    risk = entry_risk(entry, risks or {}) or "-"
    parts = [when,
             str(entry.get("event", "-")),
             f"tool={entry.get('tool', '-')}",
             f"risk={risk}",
             f"status={entry.get('status', '-')}"]
    if entry.get("decided_by"):
        parts.append(f"decided_by={entry['decided_by']}")
    if entry.get("request_id"):
        parts.append(f"request_id={entry['request_id']}")
    return "  ".join(parts)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="audit_viewer",
        description="Filter and display the HITL audit log (JSONL).")
    parser.add_argument("path", help="path to the audit JSONL file")
    parser.add_argument("--tool", help="case-insensitive tool substring")
    parser.add_argument("--risk", choices=RISK_LEVELS,
                        help="risk level (joined via request_id for "
                             "decided entries)")
    parser.add_argument("--decision", choices=DECISIONS,
                        help="approval status to keep")
    parser.add_argument("--event", help="event name, e.g. approval_decided")
    parser.add_argument("--json", action="store_true",
                        help="emit matched entries as JSON instead of text")
    parser.add_argument("--summary", action="store_true",
                        help="print counts by event/status/risk for the "
                             "matched entries")
    args = parser.parse_args(argv)

    try:
        entries = load_audit_entries(args.path)
    except FileNotFoundError:
        print(f"error: no such file: {args.path}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    matched = filter_entries(entries, tool=args.tool, risk=args.risk,
                             decision=args.decision, event=args.event)
    if args.json:
        print(json.dumps(matched, indent=2, default=str))
    else:
        risks = _risk_by_request(entries)
        for entry in matched:
            print(format_entry(entry, risks))
        print(f"{len(matched)} of {len(entries)} entries matched",
              file=sys.stderr)
    if args.summary:
        print(json.dumps(summarize(matched), indent=2, sort_keys=True),
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
