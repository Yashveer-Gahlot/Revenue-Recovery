"""Tests for the ROI evaluation.

These figures go in front of reviewers, so the arithmetic is pinned exactly and
the honesty constraints (unmodelled actions contribute zero, write-offs never
count as recovery, a broken chain invalidates the report) are asserted rather
than assumed.
"""

from __future__ import annotations

import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import LLMDecisionError, RecoveryAgent, StubDecisionClient  # noqa: E402
from audit import AuditLogger, verify_chain  # noqa: E402
from evaluator import RECOVERY_MODEL, evaluate, load_run  # noqa: E402
from models import DeclineCode, FailedTransaction  # noqa: E402


def txn(id: str, amount: str, code=DeclineCode.INSUFFICIENT_FUNDS, days=1, attempts=0, ltv="100.00"):
    return FailedTransaction(
        id=id, amount=Decimal(amount), decline_code=code,
        days_overdue=days, contact_attempts=attempts, customer_ltv=Decimal(ltv),
    )


# Each row is chosen to land on one specific action.
SILENT_RETRY = txn("txn_silent000001", "100.00")                                   # recent, untouched
EMAIL_CARD = txn("txn_email0000001", "200.00", code=DeclineCode.STOLEN_CARD)        # hard decline
HALT = txn("txn_halt00000001", "400.00", attempts=3)                               # fatigue
ESCALATE = txn("txn_escalate0001", "800.00", days=30, ltv="900.00")                # aged + valuable
DELAY = txn("txn_delay00000001", "50.00", days=8, attempts=1)                      # funding timing
DISCOUNT = txn("txn_discount0001", "1000.00", days=8, attempts=2, ltv="5000.00")   # churn risk

ALL_ROWS = [SILENT_RETRY, EMAIL_CARD, HALT, ESCALATE, DELAY, DISCOUNT]


def build_log(tmp_path: Path, rows, client=None, name="audit.jsonl") -> Path:
    path = tmp_path / name
    agent = RecoveryAgent(decision_client=client or StubDecisionClient())
    with AuditLogger(path, fsync=False) as audit:
        for i, row in enumerate(rows, start=1):
            audit.log(agent.adjudicate(row), row_number=i)
    return path


def evaluate_log(path: Path, all_runs: bool = False):
    chain = verify_chain(path)
    records, run_ids = load_run(path, all_runs=all_runs)
    return evaluate(records, path, run_ids, chain.ok, str(chain), chain.records)


@pytest.fixture()
def full(tmp_path: Path):
    return evaluate_log(build_log(tmp_path, ALL_ROWS))


# ---------------------------------------------------------------------------
# Metric 1 -- revenue at risk
# ---------------------------------------------------------------------------


def test_revenue_at_risk_is_the_sum_of_every_failed_charge(full) -> None:
    assert full.transactions == 6
    assert full.revenue_at_risk == Decimal("2550.00")  # 100+200+400+800+50+1000


def test_risk_splits_by_decline_type(full) -> None:
    assert full.hard_at_risk == Decimal("200.00")
    assert full.soft_at_risk == Decimal("2350.00")
    assert full.soft_at_risk + full.hard_at_risk == full.revenue_at_risk


def test_ltv_exposure_is_tracked_separately_from_the_charge(full) -> None:
    assert full.ltv_exposure == Decimal("6300.00")  # 100x4 + 900 + 5000
    assert full.ltv_exposure != full.revenue_at_risk


# ---------------------------------------------------------------------------
# Metric 2 -- projected recovery
# ---------------------------------------------------------------------------


def test_projection_applies_the_stated_rates_and_nothing_else(full) -> None:
    by_action = {r.action: r for r in full.rolls}
    # 60% of $100 silent_retry + 20% of $200 email_for_new_card
    assert by_action["silent_retry"].projected == Decimal("60.00")
    assert by_action["email_for_new_card"].projected == Decimal("40.00")
    assert full.projected_recovery == Decimal("100.00")


@pytest.mark.parametrize("action", ["schedule_mandate_retry", "halt_and_churn", "escalate_to_sales", "send_discount"])
def test_unmodelled_actions_contribute_exactly_zero(full, action: str) -> None:
    roll = next(r for r in full.rolls if r.action == action)
    assert roll.assumed_rate is None
    assert roll.projected == Decimal("0.00")
    assert not roll.modelled


def test_projection_is_a_floor_over_a_subset_not_a_forecast(full) -> None:
    assert full.modelled_gross == Decimal("300.00")          # 100 + 200
    assert full.unmodelled_gross == Decimal("2250.00")
    assert full.modelled_gross + full.unmodelled_gross == full.revenue_at_risk
    assert full.projected_recovery < full.revenue_at_risk


def test_written_off_money_is_never_counted_as_recovery(full) -> None:
    assert full.written_off == Decimal("400.00")
    halt = next(r for r in full.rolls if r.action == "halt_and_churn")
    assert halt.projected == Decimal("0.00")


def test_rates_come_from_the_documented_model() -> None:
    assert RECOVERY_MODEL == {
        "silent_retry": Decimal("0.60"),
        "email_for_new_card": Decimal("0.20"),
    }


def test_no_measured_recovery_is_claimed_anywhere(tmp_path: Path) -> None:
    """The mocked execution layer settles nothing, so nothing is measured."""
    path = build_log(tmp_path, ALL_ROWS)
    for line in path.read_text().splitlines():
        record = json.loads(line)
        assert "settled" not in record and "measured" not in record


# ---------------------------------------------------------------------------
# Metric 3 -- actions blocked by stopping rules
# ---------------------------------------------------------------------------


def test_blocked_actions_are_counted_per_rule(full) -> None:
    by_rule = {b.rule: b for b in full.blocked}
    assert set(by_rule) == {
        "hard_decline_terminal", "contact_fatigue_exhausted", "high_value_aged_receivable",
    }
    assert full.blocked_total == 3
    assert by_rule["hard_decline_terminal"].gross == Decimal("200.00")
    assert by_rule["contact_fatigue_exhausted"].gross == Decimal("400.00")
    assert by_rule["high_value_aged_receivable"].gross == Decimal("800.00")


def test_only_provable_blocks_are_labelled_provable(full) -> None:
    by_rule = {b.rule: b for b in full.blocked}
    assert by_rule["hard_decline_terminal"].provable is True
    assert by_rule["contact_fatigue_exhausted"].provable is False
    assert by_rule["high_value_aged_receivable"].provable is False
    assert full.provable_blocks == 1
    assert full.provable_block_value == Decimal("200.00")


def test_blocked_count_matches_rows_that_bypassed_the_model(full) -> None:
    assert full.blocked_total == full.by_source["policy"]


# ---------------------------------------------------------------------------
# Metric 4 -- exception list
# ---------------------------------------------------------------------------


def test_clean_run_reports_no_exceptions(full) -> None:
    assert full.exceptions == []


def test_degraded_rows_appear_as_exceptions(tmp_path: Path) -> None:
    class Outage:
        def propose(self, transaction):
            raise LLMDecisionError("API error 529: overloaded_error")

    ev = evaluate_log(build_log(tmp_path, [SILENT_RETRY, DELAY, EMAIL_CARD], client=Outage()))

    assert len(ev.exceptions) == 2  # the hard decline never needed the model
    assert {e.kind for e in ev.exceptions} == {"degraded"}
    assert all("529" in e.detail for e in ev.exceptions)
    assert {e.transaction_id for e in ev.exceptions} == {SILENT_RETRY.id, DELAY.id}


def test_unprocessable_rows_appear_as_exceptions(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    agent = RecoveryAgent(decision_client=StubDecisionClient())
    with AuditLogger(path, fsync=False) as audit:
        audit.log(agent.adjudicate(SILENT_RETRY), row_number=1)
        audit.log_ingest_failure(2, {"id": "txn_bad", "amount": "x"}, "amount: not a decimal")

    ev = evaluate_log(path)
    assert len(ev.exceptions) == 1
    assert ev.exceptions[0].kind == "unprocessed"
    assert ev.exceptions[0].row_number == 2
    assert ev.exceptions[0].amount is None


def test_exceptions_do_not_inflate_the_transaction_count(tmp_path: Path) -> None:
    """An unparseable row has no amount and must not enter revenue at risk."""
    path = tmp_path / "audit.jsonl"
    agent = RecoveryAgent(decision_client=StubDecisionClient())
    with AuditLogger(path, fsync=False) as audit:
        audit.log(agent.adjudicate(SILENT_RETRY), row_number=1)
        audit.log_ingest_failure(2, {"id": "txn_bad", "amount": "9999.00"}, "bad decline_code")

    ev = evaluate_log(path)
    assert ev.transactions == 1
    assert ev.revenue_at_risk == Decimal("100.00")


# ---------------------------------------------------------------------------
# Provenance and trust
# ---------------------------------------------------------------------------


def test_a_transaction_adjudicated_twice_is_counted_once(tmp_path: Path) -> None:
    """Re-running a batch must not silently double the money at risk."""
    path = tmp_path / "audit.jsonl"
    agent = RecoveryAgent(decision_client=StubDecisionClient())
    with AuditLogger(path, fsync=False) as audit:
        audit.log(agent.adjudicate(SILENT_RETRY), row_number=1)
    with AuditLogger(path, fsync=False) as audit:
        audit.log(agent.adjudicate(SILENT_RETRY), row_number=1)

    ev = evaluate_log(path, all_runs=True)
    assert ev.transactions == 1
    assert ev.superseded == 1
    assert ev.revenue_at_risk == Decimal("100.00")


def test_default_evaluates_only_the_latest_run(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    agent = RecoveryAgent(decision_client=StubDecisionClient())
    with AuditLogger(path, fsync=False) as first:
        first.log(agent.adjudicate(SILENT_RETRY), row_number=1)
    with AuditLogger(path, fsync=False) as second:
        second.log(agent.adjudicate(EMAIL_CARD), row_number=1)
        latest_run = second.run_id

    ev = evaluate_log(path)
    assert ev.run_ids == [latest_run]
    assert ev.transactions == 1
    assert ev.revenue_at_risk == Decimal("200.00")


def test_report_flags_a_tampered_log(tmp_path: Path) -> None:
    path = build_log(tmp_path, ALL_ROWS)
    lines = path.read_text().splitlines()
    forged = json.loads(lines[0])
    forged["input"]["amount"] = "999999.00"  # inflate the headline number
    lines[0] = json.dumps(forged)
    path.write_text("\n".join(lines) + "\n")

    ev = evaluate_log(path)
    assert ev.chain_ok is False
    assert "BROKEN" in ev.chain_detail


def test_cli_exits_nonzero_on_a_broken_chain(tmp_path: Path, capsys) -> None:
    from evaluator import main

    path = build_log(tmp_path, ALL_ROWS)
    lines = path.read_text().splitlines()
    forged = json.loads(lines[0])
    forged["chosen_action"] = "halt_and_churn"  # must differ from the real value
    lines[0] = json.dumps(forged)
    path.write_text("\n".join(lines) + "\n")

    assert main(["--log", str(path)]) == 4
    # Rich wraps inside the banner, so compare on normalised whitespace.
    printed = " ".join(capsys.readouterr().out.split())
    assert "AUDIT CHAIN INTEGRITY CHECK FAILED" in printed
    assert "Do not report them." in printed


def test_cli_renders_a_clean_log(tmp_path: Path, capsys) -> None:
    from evaluator import main

    assert main(["--log", str(build_log(tmp_path, ALL_ROWS))]) == 0
    out = capsys.readouterr().out
    assert "PROJECTED, NOT MEASURED" in out
    assert "$2,550.00" in out  # revenue at risk
    assert "$100.00" in out    # projected recovery
    assert "no data" in out    # the measured column stays empty
