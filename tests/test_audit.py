"""Tests for the audit trail: completeness, transparency, and tamper evidence."""

from __future__ import annotations

import json
import sys
import threading
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import (  # noqa: E402
    DecisionSource,
    LLMDecisionError,
    PolicyEngine,
    ProposalEnvelope,
    RecoveryAgent,
    StubDecisionClient,
)
from audit import (  # noqa: E402
    AUDIT_SCHEMA_VERSION,
    AuditLogger,
    build_confidence_rationale,
    read_records,
    verify_chain,
)
from models import (  # noqa: E402
    DeclineCode,
    FailedTransaction,
    LLMAction,
    LLMConfidence,
    LLMRecoveryProposal,
    RecoveryAction,
)

REQUIRED_TOP_LEVEL = {
    "schema_version", "sequence", "record_id", "run_id", "logged_at",
    "prev_hash", "record_hash", "event", "transaction_id", "input",
    "policy", "llm", "decision_source", "chosen_action", "decision",
    "confidence_rationale", "escalated_to_human", "row_number",
}


def txn(**kw) -> FailedTransaction:
    base = dict(
        id="txn_audit000001",
        amount=Decimal("49.00"),
        decline_code=DeclineCode.INSUFFICIENT_FUNDS,
        days_overdue=1,
        contact_attempts=0,
        customer_ltv=Decimal("100.00"),
    )
    base.update(kw)
    return FailedTransaction(**base)


class Boom:
    def propose(self, transaction):
        raise LLMDecisionError("simulated outage")


@pytest.fixture()
def log_path(tmp_path: Path) -> Path:
    return tmp_path / "audit" / "recovery_audit.jsonl"


def adjudicate(transaction, client=None):
    return RecoveryAgent(decision_client=client or StubDecisionClient()).adjudicate(transaction)


# ---------------------------------------------------------------------------
# Record completeness -- the compliance contract
# ---------------------------------------------------------------------------


def test_record_carries_every_required_section(log_path: Path) -> None:
    with AuditLogger(log_path) as audit:
        audit.log(adjudicate(txn()), row_number=1)

    record = next(read_records(log_path))
    assert REQUIRED_TOP_LEVEL <= set(record)
    assert record["schema_version"] == AUDIT_SCHEMA_VERSION
    assert record["logged_at"].endswith("Z"), "timestamps must be UTC"
    # Input data, verbatim and complete.
    assert set(record["input"]) == {
        "id", "amount", "decline_code", "raw_decline_code", "promised_payment_date",
        "days_overdue", "contact_attempts", "customer_ltv", "decline_type",
        "decline_root_cause", "is_retryable",
    }
    # Root-cause analysis is promoted to its own block, not left implicit.
    assert record["root_cause_analysis"]["decline_root_cause"] == "INSUFFICIENT_BALANCE"
    assert record["recovery_status"]
    assert "scheduled" in record["retry_sequencing"]
    assert record["input"]["amount"] == "49.00", "Decimal must not go through float"


def test_llm_rows_retain_the_exact_json_output(log_path: Path) -> None:
    with AuditLogger(log_path) as audit:
        audit.log(adjudicate(txn()), row_number=1)

    record = next(read_records(log_path))
    assert record["decision_source"] == DecisionSource.LLM.value
    assert record["llm"]["invoked"] is True
    raw = record["llm"]["raw_json_output"]
    assert isinstance(raw, str), "the model's output must be kept as emitted text"
    # The retained text is the real artefact, not a re-serialisation of our parse.
    assert json.loads(raw) == record["llm"]["parsed_output"]
    assert record["llm"]["parsed_output"]["action"] == record["chosen_action"]


def test_policy_rows_record_why_no_model_was_called(log_path: Path) -> None:
    with AuditLogger(log_path) as audit:
        audit.log(adjudicate(txn(decline_code=DeclineCode.STOLEN_CARD)), row_number=1)

    record = next(read_records(log_path))
    assert record["llm"]["invoked"] is False
    assert record["llm"]["raw_json_output"] is None
    assert record["llm"]["skip_reason"] == "bypassed by policy engine"
    assert record["policy"]["rule_fired"] == "hard_decline_terminal"
    assert record["policy"]["bypassed_llm"] is True


def test_record_pins_the_thresholds_in_force_at_decision_time(log_path: Path) -> None:
    """A record that cannot state its own thresholds is unreviewable later."""
    with AuditLogger(log_path) as audit:
        audit.log(adjudicate(txn(contact_attempts=5)), row_number=1)

    config = next(read_records(log_path))["policy"]["configuration"]
    assert config["thresholds"] == {
        "max_contact_attempts": 3, "aging_days": 14, "high_value_ltv": "500",
    }
    assert config["rules_in_order"] == [
        "unknown_decline_quarantine", "hard_decline_terminal",
        "promise_to_pay_outstanding", "contact_fatigue_exhausted",
        "high_value_aged_receivable",
    ]
    assert config["retry_sequencer"]["salary_days"] == [1, 15]
    assert config["retry_sequencer"]["retry_hour_utc"] == 9


def test_ingest_failures_are_logged_so_rows_are_never_silently_dropped(log_path: Path) -> None:
    with AuditLogger(log_path) as audit:
        audit.log_ingest_failure(7, {"id": "txn_bad", "amount": "-5"}, "amount must be > 0")

    record = next(read_records(log_path))
    assert record["event"] == "ingest_failure"
    assert record["row_number"] == 7
    assert record["raw_row"]["amount"] == "-5"


# ---------------------------------------------------------------------------
# confidence_rationale
# ---------------------------------------------------------------------------


def test_policy_rationale_cites_the_actual_comparison() -> None:
    text = build_confidence_rationale(adjudicate(txn(contact_attempts=4)))
    assert text.startswith("CERTAIN (deterministic).")
    assert "contact_attempts=4" in text and "ceiling of 3" in text
    assert "No model was consulted" in text


def test_escalation_rationale_cites_both_thresholds() -> None:
    text = build_confidence_rationale(adjudicate(txn(days_overdue=30, customer_ltv=Decimal("900"))))
    assert "days_overdue=30 exceeded 14" in text
    assert "customer_ltv=900.00 exceeded 500" in text


def test_llm_rationale_reports_calibrated_confidence_and_cleared_guardrails() -> None:
    text = build_confidence_rationale(adjudicate(txn()))
    assert text.startswith(("HIGH", "MEDIUM", "LOW"))
    assert "model self-reported" in text
    assert "Guardrails cleared" in text
    assert "stub://deterministic" in text


def test_fallback_rationale_admits_it_has_no_confidence() -> None:
    text = build_confidence_rationale(adjudicate(txn(), client=Boom()))
    assert text.startswith("NONE (degraded).")
    assert "simulated outage" in text
    assert "must be re-adjudicated" in text


def test_confidence_rationale_differs_by_tier(log_path: Path) -> None:
    outcomes = [
        adjudicate(txn(decline_code=DeclineCode.STOLEN_CARD)),
        adjudicate(txn()),
        adjudicate(txn(), client=Boom()),
    ]
    prefixes = {build_confidence_rationale(o).split()[0] for o in outcomes}
    assert len(prefixes) == 3, "each tier must be distinguishable at a glance"


# ---------------------------------------------------------------------------
# Tamper evidence
# ---------------------------------------------------------------------------


def test_clean_chain_verifies(log_path: Path) -> None:
    with AuditLogger(log_path) as audit:
        for i in range(5):
            audit.log(adjudicate(txn(id=f"txn_seq{i:08d}")), row_number=i + 1)

    result = verify_chain(log_path)
    assert result.ok and result.records == 5


def test_editing_a_record_breaks_the_chain(log_path: Path) -> None:
    with AuditLogger(log_path) as audit:
        for i in range(4):
            audit.log(adjudicate(txn(id=f"txn_seq{i:08d}")), row_number=i + 1)

    lines = log_path.read_text().splitlines()
    forged = json.loads(lines[1])
    forged["chosen_action"] = RecoveryAction.HALT_AND_CHURN.value  # quietly rewrite history
    lines[1] = json.dumps(forged, ensure_ascii=False)
    log_path.write_text("\n".join(lines) + "\n")

    result = verify_chain(log_path)
    assert not result.ok
    assert result.first_bad_sequence == 2
    assert "record_hash" in (result.reason or "")


def test_deleting_a_record_breaks_the_chain(log_path: Path) -> None:
    with AuditLogger(log_path) as audit:
        for i in range(4):
            audit.log(adjudicate(txn(id=f"txn_seq{i:08d}")), row_number=i + 1)

    lines = log_path.read_text().splitlines()
    del lines[1]
    log_path.write_text("\n".join(lines) + "\n")

    result = verify_chain(log_path)
    assert not result.ok and result.first_bad_sequence == 3


def test_reordering_records_breaks_the_chain(log_path: Path) -> None:
    with AuditLogger(log_path) as audit:
        for i in range(4):
            audit.log(adjudicate(txn(id=f"txn_seq{i:08d}")), row_number=i + 1)

    lines = log_path.read_text().splitlines()
    lines[1], lines[2] = lines[2], lines[1]
    log_path.write_text("\n".join(lines) + "\n")
    assert not verify_chain(log_path).ok


def test_chain_continues_across_runs(log_path: Path) -> None:
    """A compliance trail spans runs; a second run must not restart the chain."""
    with AuditLogger(log_path) as first:
        first.log(adjudicate(txn(id="txn_run1000001")), row_number=1)
    with AuditLogger(log_path) as second:
        second.log(adjudicate(txn(id="txn_run2000001")), row_number=1)
        assert second.run_id != first.run_id

    records = list(read_records(log_path))
    assert [r["sequence"] for r in records] == [1, 2]
    assert records[1]["prev_hash"] == records[0]["record_hash"]
    assert verify_chain(log_path).ok


def test_concurrent_writers_produce_an_intact_chain(log_path: Path) -> None:
    with AuditLogger(log_path) as audit:
        def worker(start: int) -> None:
            for i in range(10):
                audit.log(adjudicate(txn(id=f"txn_t{start:02d}{i:06d}")), row_number=start + i)

        threads = [threading.Thread(target=worker, args=(n * 10,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    result = verify_chain(log_path)
    assert result.ok and result.records == 40


def test_appending_after_corruption_is_refused(log_path: Path) -> None:
    with AuditLogger(log_path) as audit:
        audit.log(adjudicate(txn()), row_number=1)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("{ this is not json\n")

    with pytest.raises(RuntimeError, match="corrupt record"):
        AuditLogger(log_path)


def test_run_summary_seals_the_batch(log_path: Path) -> None:
    with AuditLogger(log_path) as audit:
        audit.log(adjudicate(txn()), row_number=1)
        audit.log_run_summary({"processed": 1, "interrupted": False})

    last = list(read_records(log_path))[-1]
    assert last["event"] == "run_summary"
    assert last["summary"]["processed"] == 1
    assert verify_chain(log_path).ok
