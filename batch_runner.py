#!/usr/bin/env python3
"""Batch driver: adjudicate a CSV of failed payments and write an audit trail.

Concurrency
-----------
Adjudication is network-bound only for the rows that actually reach the model;
policy-resolved rows return in microseconds without touching the network. Rows
are therefore fanned out across a small thread pool (the work is I/O-bound, so
threads are the right tool and the GIL is not a factor), while **audit writes
happen on the main thread as futures complete**. Keeping the writer
single-threaded means the hash chain is linked in one place and an ``fsync``
storm cannot form across workers.

Records are written in completion order rather than input order: a batch that
dies halfway through should have durably logged everything it finished, and
``row_number`` on every record recovers the input ordering anyway.

Failure handling
----------------
The batch is built so that no single bad row can end the run, and so that
nothing is quietly lost:

* A row that fails schema validation is logged as an ``ingest_failure`` and the
  run continues. The audit log therefore always accounts for every input row.
* An API error, refusal, or unexpected client exception degrades that row to
  the reversible ``delay_retry`` and marks it ``fallback`` -- handled inside
  :meth:`agent.RecoveryAgent.adjudicate`.
* A failure to *write* the audit record is fatal and aborts the batch. Acting
  on a decision that could not be recorded is the one failure a compliance
  system must not tolerate, so this path fails closed.
* ``Ctrl-C`` stops scheduling new work, seals the log with a summary marked
  ``interrupted``, and reports what was completed.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence

from pydantic import ValidationError

from agent import (
    AgentOutcome,
    AnthropicDecisionClient,
    DecisionClient,
    DecisionSource,
    RecoveryAgent,
    StubDecisionClient,
    DEFAULT_MODEL,
)
from audit import AuditLogger, verify_chain
from models import FailedTransaction

logger = logging.getLogger("revenue_recovery.batch")

DEFAULT_INPUT = Path("data") / "failed_payments.csv"
DEFAULT_AUDIT_LOG = Path("audit") / "recovery_audit.jsonl"
DEFAULT_WORKERS = 8

__all__ = ["BatchEvent", "BatchReport", "iter_rows", "run_batch"]


@dataclass(frozen=True)
class BatchEvent:
    """Emitted once per input row, immediately after it is durably audited.

    Exists so a live UI can follow the real pipeline instead of reimplementing
    it. The event fires *after* the audit write, so anything a caller renders
    from it is already on disk.
    """

    kind: str  # "decision" | "ingest_failure"
    row_number: int
    outcome: Optional[AgentOutcome] = None
    transaction_id: Optional[str] = None
    error: Optional[str] = None


class AuditWriteError(RuntimeError):
    """Raised when the audit trail cannot be written; the batch fails closed."""


@dataclass
class BatchReport:
    """Everything the operator needs to know about one batch run."""

    run_id: str
    audit_path: Path
    as_of: Optional[datetime] = None
    total_rows: int = 0
    processed: int = 0
    ingest_failures: int = 0
    interrupted: bool = False
    elapsed_s: float = 0.0
    by_source: Counter = field(default_factory=Counter)
    by_action: Counter = field(default_factory=Counter)
    by_confidence: Counter = field(default_factory=Counter)
    by_rule: Counter = field(default_factory=Counter)
    by_root_cause: Counter = field(default_factory=Counter)
    by_status: Counter = field(default_factory=Counter)
    by_retry_strategy: Counter = field(default_factory=Counter)
    escalations: int = 0
    llm_calls: int = 0
    llm_latency_ms_total: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0

    def as_summary(self) -> dict[str, Any]:
        """The dict sealed into the audit log as the run's own record."""
        return {
            "run_id": self.run_id,
            "total_rows": self.total_rows,
            "processed": self.processed,
            "ingest_failures": self.ingest_failures,
            "interrupted": self.interrupted,
            "elapsed_s": round(self.elapsed_s, 3),
            "by_source": dict(self.by_source),
            "by_action": dict(self.by_action),
            "by_confidence": dict(self.by_confidence),
            "by_policy_rule": dict(self.by_rule),
            "by_decline_root_cause": dict(self.by_root_cause),
            "by_recovery_status": dict(self.by_status),
            "by_retry_strategy": dict(self.by_retry_strategy),
            "as_of": self.as_of.isoformat() if self.as_of else None,
            "escalations": self.escalations,
            "llm_calls": self.llm_calls,
            "tokens": {"input": self.input_tokens, "output": self.output_tokens},
        }

    def record(self, outcome: AgentOutcome) -> None:
        self.processed += 1
        self.by_source[outcome.source.value] += 1
        self.by_action[outcome.decision.action_taken.value] += 1
        if outcome.rule_name:
            self.by_rule[outcome.rule_name] += 1
        self.by_root_cause[outcome.transaction.decline_root_cause.value] += 1
        if outcome.decision.status:
            self.by_status[outcome.decision.status.value] += 1
        if outcome.decision.retry_schedule:
            self.by_retry_strategy[outcome.decision.retry_schedule.strategy.value] += 1
        if outcome.decision.escalated_to_human:
            self.escalations += 1
        envelope = outcome.envelope
        if envelope is not None:
            self.llm_calls += 1
            self.by_confidence[envelope.proposal.confidence.value] += 1
            if envelope.latency_ms:
                self.llm_latency_ms_total += envelope.latency_ms
            usage = envelope.usage or {}
            self.input_tokens += int(usage.get("input_tokens") or 0)
            self.output_tokens += int(usage.get("output_tokens") or 0)
        elif outcome.source is DecisionSource.FALLBACK:
            self.by_confidence["none (degraded)"] += 1


def iter_rows(path: Path, limit: int | None = None) -> Iterator[tuple[int, dict[str, str]]]:
    """Stream ``(row_number, raw_row)`` pairs, 1-indexed by data row."""
    with path.open(newline="", encoding="utf-8") as handle:
        for row_number, raw in enumerate(csv.DictReader(handle), start=1):
            if limit is not None and row_number > limit:
                return
            yield row_number, raw


def run_batch(
    rows: Sequence[tuple[int, dict[str, str]]],
    agent: RecoveryAgent,
    audit: AuditLogger,
    workers: int = DEFAULT_WORKERS,
    progress_every: int = 0,
    lenient: bool = False,
    on_event: Optional[Callable[[BatchEvent], None]] = None,
    as_of: Optional[datetime] = None,
) -> BatchReport:
    """Adjudicate every row, auditing each one exactly once."""
    # One reference instant for the whole batch: a long run must not judge its
    # first and last rows against different days, or the promise-to-pay and
    # retry windows would drift mid-batch.
    as_of = (as_of or datetime.now(timezone.utc)).astimezone(timezone.utc)
    report = BatchReport(
        run_id=audit.run_id, audit_path=audit.path, total_rows=len(rows), as_of=as_of
    )
    started = time.perf_counter()

    # Validate up front so a malformed row is recorded as an ingest failure
    # rather than exploding inside a worker thread.
    build = FailedTransaction.from_raw if lenient else (lambda r: FailedTransaction(**r))
    transactions: list[tuple[int, FailedTransaction]] = []
    for row_number, raw in rows:
        try:
            transactions.append((row_number, build(raw)))
        except ValidationError as exc:
            report.ingest_failures += 1
            errors = "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
            )
            logger.warning("row %d failed validation: %s", row_number, errors)
            _audit_or_die(audit, lambda: audit.log_ingest_failure(row_number, raw, errors))
            if on_event is not None:
                on_event(
                    BatchEvent(
                        kind="ingest_failure",
                        row_number=row_number,
                        transaction_id=raw.get("id") or None,
                        error=errors,
                    )
                )

    def _log(outcome: AgentOutcome, row_number: int) -> None:
        _audit_or_die(audit, lambda: audit.log(outcome, row_number=row_number))
        report.record(outcome)
        if on_event is not None:
            on_event(
                BatchEvent(
                    kind="decision",
                    row_number=row_number,
                    outcome=outcome,
                    transaction_id=outcome.transaction.id,
                )
            )
        if progress_every and report.processed % progress_every == 0:
            print(
                f"  ... {report.processed}/{len(transactions)} adjudicated",
                file=sys.stderr,
                flush=True,
            )

    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures: dict[Future[AgentOutcome], tuple[int, FailedTransaction]] = {
                pool.submit(agent.adjudicate, txn, as_of): (row_number, txn)
                for row_number, txn in transactions
            }
            try:
                for future in as_completed(futures):
                    row_number, txn = futures[future]
                    try:
                        outcome = future.result()
                    except Exception as exc:  # noqa: BLE001 - one row must not end the run
                        logger.exception("row %d (%s) raised", row_number, txn.id)
                        outcome = agent.fallback_outcome(
                            txn, f"unhandled {type(exc).__name__}: {exc}"
                        )
                    _log(outcome, row_number)
            except KeyboardInterrupt:
                report.interrupted = True
                logger.warning("interrupted; cancelling %d pending rows", len(futures))
                for future in futures:
                    future.cancel()
    except KeyboardInterrupt:  # raised again while the pool drains
        report.interrupted = True

    report.elapsed_s = time.perf_counter() - started
    _audit_or_die(audit, lambda: audit.log_run_summary(report.as_summary()))
    return report


def _audit_or_die(audit: AuditLogger, write: Any) -> None:
    """Write an audit record or abort the batch.

    Fail-closed: an unrecorded decision is worse than a stalled batch.
    """
    try:
        write()
    except Exception as exc:  # noqa: BLE001 - deliberately broad; this is terminal
        raise AuditWriteError(
            f"could not write to the audit trail at {audit.path}: {exc}. "
            "Aborting: decisions must not be produced without a durable record."
        ) from exc


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _bar(count: int, total: int, width: int = 24) -> str:
    filled = 0 if total == 0 else round(width * count / total)
    return "#" * filled + "." * (width - filled)


def format_report(report: BatchReport, chain: Any | None) -> str:
    total = report.processed or 1
    lines = [
        "",
        "=" * 72,
        f"BATCH {report.run_id}"
        + ("  [INTERRUPTED]" if report.interrupted else ""),
        "=" * 72,
        f"  rows in file          {report.total_rows}",
        f"  adjudicated           {report.processed}",
        f"  ingest failures       {report.ingest_failures}",
        f"  elapsed               {report.elapsed_s:.2f}s "
        f"({report.processed / max(report.elapsed_s, 1e-9):.1f} rows/s)",
        "",
        "  Decision tier",
    ]
    for source, count in report.by_source.most_common():
        lines.append(f"    {source:<12} {count:>4}  {_bar(count, total)} {count / total:>4.0%}")
    if report.llm_calls:
        avg = report.llm_latency_ms_total / report.llm_calls
        lines += [
            "",
            f"  LLM calls             {report.llm_calls} "
            f"(avg {avg:.0f} ms, {report.input_tokens} in / {report.output_tokens} out tokens)",
            f"  LLM calls avoided     {report.by_source.get('policy', 0)} "
            f"({report.by_source.get('policy', 0) / total:.0%} of the batch)",
        ]
    if report.by_confidence:
        lines += ["", "  Confidence (discretionary rows)"]
        for level, count in report.by_confidence.most_common():
            lines.append(f"    {level:<16} {count:>4}")
    if report.by_root_cause:
        lines += ["", "  Decline root cause"]
        for cause, count in report.by_root_cause.most_common():
            lines.append(f"    {cause:<28} {count:>4}  {_bar(count, total)} {count / total:>4.0%}")
    if report.by_retry_strategy:
        lines += ["", "  Mandate retry windows"]
        for strategy, count in report.by_retry_strategy.most_common():
            lines.append(f"    {strategy:<28} {count:>4}")
    if report.by_status:
        lines += ["", "  Recovery status"]
        for status, count in report.by_status.most_common():
            lines.append(f"    {status:<28} {count:>4}")
    if report.by_rule:
        lines += ["", "  Policy rules fired"]
        for rule, count in report.by_rule.most_common():
            lines.append(f"    {rule:<32} {count:>4}")
    lines += ["", "  Actions"]
    for action, count in report.by_action.most_common():
        lines.append(f"    {action:<20} {count:>4}  {_bar(count, total)} {count / total:>4.0%}")
    lines += [
        "",
        f"  escalated to a human  {report.escalations}",
        "",
        f"  audit trail           {report.audit_path}",
    ]
    if chain is not None:
        lines.append(f"  integrity             {chain}")
    lines.append("=" * 72)
    return "\n".join(lines)


def _print_records(path: Path, count: int, per_source: bool) -> None:
    from audit import read_records

    records = [r for r in read_records(path) if r.get("event") == "decision"]
    chosen: list[dict[str, Any]] = []
    if per_source:
        seen: set[str] = set()
        for record in records:
            source = record["decision_source"]
            if source not in seen:
                seen.add(source)
                chosen.append(record)
    else:
        chosen = records[:count]
    for record in chosen:
        print("\n" + "-" * 72)
        print(f"AUDIT RECORD  seq={record['sequence']}  source={record['decision_source']}")
        print("-" * 72)
        print(json.dumps(record, indent=2))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch-adjudicate failed payments with a tamper-evident audit trail.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="CSV of failed payments.")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N rows.")
    parser.add_argument("--offline", action="store_true", help="Use the stub tier; no API calls.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Claude model id.")
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS,
        help="Concurrent adjudications. Raising this can trip API rate limits.",
    )
    parser.add_argument(
        "--audit-log", type=Path, default=DEFAULT_AUDIT_LOG, help="JSONL audit trail (appended)."
    )
    parser.add_argument(
        "--show-records", type=int, default=0, help="Pretty-print the first N audit records."
    )
    parser.add_argument(
        "--sample-per-source", action="store_true",
        help="Pretty-print one audit record per decision tier.",
    )
    parser.add_argument(
        "--lenient", action="store_true",
        help=(
            "Normalise decline codes on ingest (case, whitespace, known gateway "
            "synonyms) and quarantine unrecognised ones as unknown_decline, which "
            "the policy engine halts for manual review. Without this an unknown "
            "code is an ingest failure and the row is never adjudicated."
        ),
    )
    parser.add_argument("--no-verify", action="store_true", help="Skip the hash-chain check.")
    parser.add_argument("--no-fsync", action="store_true", help="Skip fsync (faster, not durable).")
    parser.add_argument("--verbose", "-v", action="store_true", help="Log warnings and progress.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)-7s %(message)s",
    )

    if not args.input.exists():
        print(f"error: {args.input} not found -- run data_generator.py first", file=sys.stderr)
        return 2

    client: Optional[DecisionClient]
    if args.offline:
        client = StubDecisionClient()
        print("Running OFFLINE: stub decision tier, no API calls.")
    else:
        if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
            print(
                "note: no ANTHROPIC_API_KEY/ANTHROPIC_AUTH_TOKEN set; relying on an "
                "`ant auth login` profile. Use --offline to skip the API entirely.",
                file=sys.stderr,
            )
        client = AnthropicDecisionClient(model=args.model)

    rows = list(iter_rows(args.input, args.limit))
    print(f"Adjudicating {len(rows)} row(s) from {args.input} with {args.workers} worker(s)...")

    agent = RecoveryAgent(decision_client=client)
    try:
        with AuditLogger(args.audit_log, fsync=not args.no_fsync) as audit:
            report = run_batch(
                rows,
                agent,
                audit,
                workers=args.workers,
                progress_every=25 if args.verbose else 0,
                lenient=args.lenient,
            )
    except AuditWriteError as exc:
        print(f"\nFATAL: {exc}", file=sys.stderr)
        return 3

    chain = None if args.no_verify else verify_chain(args.audit_log)
    print(format_report(report, chain))

    if args.show_records or args.sample_per_source:
        _print_records(args.audit_log, args.show_records, args.sample_per_source)

    if chain is not None and not chain.ok:
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
