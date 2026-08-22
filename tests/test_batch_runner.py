"""Tests for the batch driver: accounting, resilience, and fail-closed auditing."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import LLMDecisionError, RecoveryAgent, StubDecisionClient  # noqa: E402
from audit import AuditLogger, read_records, verify_chain  # noqa: E402
from batch_runner import AuditWriteError, iter_rows, run_batch  # noqa: E402

HEADER = ["id", "amount", "decline_code", "days_overdue", "contact_attempts", "customer_ltv"]


def write_csv(path: Path, rows: list[list[str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        writer.writerows(rows)
    return path


def good_row(n: int, code: str = "insufficient_funds", attempts: str = "0") -> list[str]:
    return [f"txn_batch{n:07d}", "49.00", code, "3", attempts, "250.00"]


class Outage:
    def propose(self, transaction):
        raise LLMDecisionError("issuer API unreachable")


@pytest.fixture()
def paths(tmp_path: Path):
    return tmp_path / "in.csv", tmp_path / "audit.jsonl"


def run(csv_path: Path, log_path: Path, client=None, workers: int = 4):
    agent = RecoveryAgent(decision_client=client or StubDecisionClient())
    rows = list(iter_rows(csv_path))
    with AuditLogger(log_path, fsync=False) as audit:
        return run_batch(rows, agent, audit, workers=workers)


def decisions(log_path: Path) -> list[dict]:
    return [r for r in read_records(log_path) if r["event"] == "decision"]


# ---------------------------------------------------------------------------
# Accounting -- every input row must be accounted for
# ---------------------------------------------------------------------------


def test_every_row_produces_exactly_one_audit_record(paths) -> None:
    csv_path, log_path = paths
    write_csv(csv_path, [good_row(i) for i in range(25)])

    report = run(csv_path, log_path)

    assert report.total_rows == 25
    assert report.processed == 25
    logged = decisions(log_path)
    assert len(logged) == 25
    assert len({r["transaction_id"] for r in logged}) == 25
    assert sorted(r["row_number"] for r in logged) == list(range(1, 26))


def test_row_numbers_survive_out_of_order_completion(paths) -> None:
    """Records land in completion order; row_number recovers input order."""
    csv_path, log_path = paths
    write_csv(csv_path, [good_row(i) for i in range(20)])

    run(csv_path, log_path, workers=8)

    logged = decisions(log_path)
    by_row = {r["row_number"]: r["transaction_id"] for r in logged}
    assert by_row[1] == "txn_batch0000000"
    assert by_row[20] == "txn_batch0000019"


def test_malformed_rows_are_logged_and_do_not_stop_the_batch(paths) -> None:
    csv_path, log_path = paths
    write_csv(
        csv_path,
        [
            good_row(0),
            ["txn_bad00000001", "-5.00", "insufficient_funds", "3", "0", "250.00"],
            ["txn_bad00000002", "49.00", "not_a_real_code", "3", "0", "250.00"],
            good_row(3),
        ],
    )

    report = run(csv_path, log_path)

    assert report.processed == 2
    assert report.ingest_failures == 2
    records = list(read_records(log_path))
    failures = [r for r in records if r["event"] == "ingest_failure"]
    assert len(failures) == 2
    assert {f["row_number"] for f in failures} == {2, 3}
    assert any("amount" in f["error"] or "decline_code" in f["error"] for f in failures)
    # Total accounting: nothing vanished.
    assert report.processed + report.ingest_failures == report.total_rows
    assert verify_chain(log_path).ok


def test_run_summary_totals_match_the_logged_records(paths) -> None:
    csv_path, log_path = paths
    write_csv(csv_path, [good_row(i) for i in range(12)])

    report = run(csv_path, log_path)

    summary = [r for r in read_records(log_path) if r["event"] == "run_summary"][-1]["summary"]
    assert summary["processed"] == len(decisions(log_path)) == report.processed
    assert sum(summary["by_action"].values()) == report.processed
    assert sum(summary["by_source"].values()) == report.processed


# ---------------------------------------------------------------------------
# Resilience
# ---------------------------------------------------------------------------


def test_total_api_outage_still_completes_and_audits_every_row(paths) -> None:
    csv_path, log_path = paths
    write_csv(csv_path, [good_row(i) for i in range(10)])

    report = run(csv_path, log_path, client=Outage())

    assert report.processed == 10
    assert report.by_source["fallback"] == 10
    assert report.by_action["halt_for_manual_review"] == 10
    logged = decisions(log_path)
    assert all(r["llm"]["invoked"] is False for r in logged)
    assert all("issuer API unreachable" in r["llm"]["error"] for r in logged)
    assert all(r["confidence_rationale"].startswith("NONE (degraded)") for r in logged)
    assert verify_chain(log_path).ok


def test_partial_outage_mixes_tiers_without_losing_rows(paths) -> None:
    csv_path, log_path = paths
    write_csv(
        csv_path,
        [good_row(0, "stolen_card"), good_row(1, attempts="5"), good_row(2)],
    )

    report = run(csv_path, log_path, client=Outage())

    assert report.processed == 3
    assert report.by_source["policy"] == 2  # hard decline + contact fatigue
    assert report.by_source["fallback"] == 1  # only the row that needed the model
    assert verify_chain(log_path).ok


def test_unexpected_worker_exception_degrades_that_row_only(paths) -> None:
    csv_path, log_path = paths
    write_csv(csv_path, [good_row(i) for i in range(5)])

    class Exploding:
        calls = 0

        def propose(self, transaction):
            Exploding.calls += 1
            if Exploding.calls == 2:
                raise ZeroDivisionError("a bug in the client")
            return StubDecisionClient().propose(transaction)

    report = run(csv_path, log_path, client=Exploding(), workers=1)

    assert report.processed == 5
    assert report.by_source["fallback"] == 1
    assert report.by_source["llm"] == 4
    degraded = [r for r in decisions(log_path) if r["decision_source"] == "fallback"]
    assert "ZeroDivisionError" in degraded[0]["llm"]["error"]


def test_audit_write_failure_aborts_the_batch(paths) -> None:
    """Fail closed: never produce decisions that cannot be recorded."""
    csv_path, log_path = paths
    write_csv(csv_path, [good_row(i) for i in range(5)])

    class BrokenAudit(AuditLogger):
        def log(self, outcome, row_number=None):
            raise OSError("disk full")

    agent = RecoveryAgent(decision_client=StubDecisionClient())
    rows = list(iter_rows(csv_path))
    with BrokenAudit(log_path, fsync=False) as audit:
        with pytest.raises(AuditWriteError, match="must not be produced without a durable record"):
            run_batch(rows, agent, audit, workers=2)


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("workers", [1, 2, 8])
def test_results_are_independent_of_worker_count(tmp_path: Path, workers: int) -> None:
    csv_path = write_csv(
        tmp_path / f"in{workers}.csv",
        [good_row(0, "stolen_card"), good_row(1, attempts="4"), good_row(2), good_row(3)],
    )
    log_path = tmp_path / f"audit{workers}.jsonl"

    report = run(csv_path, log_path, workers=workers)

    assert report.processed == 4
    assert dict(report.by_action) == {
        "email_for_new_card": 1, "halt_and_churn": 1, "schedule_mandate_retry": 2,
    }
    assert verify_chain(log_path).ok


def test_limit_stops_reading_early(tmp_path: Path) -> None:
    csv_path = write_csv(tmp_path / "in.csv", [good_row(i) for i in range(50)])
    assert len(list(iter_rows(csv_path, limit=10))) == 10
