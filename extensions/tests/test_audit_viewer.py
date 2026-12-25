"""Tests for the structured audit-log viewer.

Entries are produced through the real ApprovalGate/AuditLog where possible,
so the viewer is checked against the format the gate actually writes —
including decided entries, which carry no risk field of their own.
"""
import json

import pytest

from agent_gateway_ext.audit_viewer import (
    filter_entries, format_entry, load_audit_entries, main, summarize,
)
from agent_gateway_ext.hitl import ApprovalGate, AuditLog


@pytest.fixture()
def audit_path(tmp_path):
    path = tmp_path / "audit.jsonl"
    gate = ApprovalGate(audit_log=AuditLog(path=str(path)))
    gate.submit("search_docs", {"query": "refund policy"})      # low, auto
    refund = gate.submit("issue_refund", {"amount": 900})       # high, pending
    gate.decide(refund.request_id, approve=False, decided_by="ops-lead")
    wire = gate.submit("wire_transfer", {"amount": 100})        # high, pending
    gate.decide(wire.request_id, approve=True, decided_by="ops-lead")
    gate.submit("update_record", {"id": 7})                     # medium, auto-approved
    return path


def test_load_round_trips_gate_output(audit_path):
    entries = load_audit_entries(audit_path)
    assert len(entries) == 6
    assert entries[0]["event"] == "approval_submitted"


def test_risk_filter_keeps_decided_entries_via_request_join(audit_path):
    entries = load_audit_entries(audit_path)
    high = filter_entries(entries, risk="high")
    # 2 submitted + 2 decided; decided rows have no risk field, so this
    # only passes if the request_id join works.
    assert len(high) == 4
    assert {e["event"] for e in high} == {
        "approval_submitted", "approval_decided"}


def test_tool_decision_and_event_filters(audit_path):
    entries = load_audit_entries(audit_path)
    assert len(filter_entries(entries, tool="REFUND")) == 2  # substring, any case
    rejected = filter_entries(entries, decision="rejected")
    assert [e["tool"] for e in rejected] == ["issue_refund"]
    decided = filter_entries(entries, event="approval_decided")
    assert len(decided) == 2
    combo = filter_entries(entries, risk="high", decision="approved")
    assert [e["tool"] for e in combo] == ["wire_transfer"]


def test_invalid_filter_values_error_instead_of_empty_result(audit_path):
    entries = load_audit_entries(audit_path)
    with pytest.raises(ValueError, match="risk must be"):
        filter_entries(entries, risk="critical")
    with pytest.raises(ValueError, match="decision must be"):
        filter_entries(entries, decision="maybe")


def test_malformed_line_fails_loudly_with_line_number(tmp_path):
    path = tmp_path / "audit.jsonl"
    path.write_text('{"event": "approval_submitted"}\nnot json\n')
    with pytest.raises(ValueError, match=r":2: invalid JSON"):
        load_audit_entries(path)
    path.write_text('["not", "an", "object"]\n')
    with pytest.raises(ValueError, match="expected a JSON object"):
        load_audit_entries(path)


def test_blank_lines_skipped_and_summary_counts(audit_path):
    entries = load_audit_entries(audit_path)
    summary = summarize(entries)
    assert summary["by_event"] == {
        "approval_submitted": 4, "approval_decided": 2}
    assert summary["by_status"]["rejected"] == 1
    assert summary["by_risk"]["high"] == 4  # joined, not just submitted rows


def test_format_entry_shows_joined_risk_and_decider(audit_path):
    entries = load_audit_entries(audit_path)
    rejected = filter_entries(entries, decision="rejected")[0]
    from agent_gateway_ext.audit_viewer import _risk_by_request
    line = format_entry(rejected, _risk_by_request(entries))
    assert "tool=issue_refund" in line
    assert "risk=high" in line
    assert "status=rejected" in line
    assert "decided_by=ops-lead" in line


def test_cli_text_json_and_error_exit_codes(audit_path, capsys, tmp_path):
    assert main([str(audit_path), "--risk", "high",
                 "--decision", "rejected"]) == 0
    out = capsys.readouterr().out
    assert "issue_refund" in out and "wire_transfer" not in out

    assert main([str(audit_path), "--json", "--tool", "wire"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert [e["tool"] for e in parsed] == ["wire_transfer", "wire_transfer"]

    assert main([str(tmp_path / "missing.jsonl")]) == 2
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{oops\n")
    assert main([str(bad)]) == 2
