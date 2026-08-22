#!/usr/bin/env python3
"""Append-only, tamper-evident audit trail for recovery decisions.

Every adjudicated transaction produces exactly one JSONL record capturing:

* ``input`` -- the full validated transaction as it entered the system.
* ``root_cause_analysis`` -- the decline's recoverability class *and* its
  ``decline_root_cause``, surfaced as its own block rather than left implicit
  in the input dump, because "why did this fail?" is a question reviewers ask
  directly and should not have to derive.
* ``retry_sequencing`` -- the computed mandate-retry window: strategy, target
  instant, backoff, and the basis for choosing it.
* ``recovery_status`` -- where the account now stands, including
  ``PROMISE_TO_PAY_PENDING`` when outreach secured a future payment date.
* ``policy`` -- which rule fired (or that none did), plus the thresholds and
  rule ordering that were in force at decision time.
* ``llm`` -- whether the model was called and, if so, its **exact JSON output**
  verbatim, alongside the model id, token usage, and latency.
* ``chosen_action`` / ``decision`` -- the action taken and the full
  :class:`models.RecoveryDecision`.
* ``confidence_rationale`` -- a plain-language statement of *why the decision
  can be relied on*, whose wording differs by tier because the basis differs:
  a threshold comparison, a calibrated model self-report, or an admission that
  no judgement was available.

Design notes for the compliance reader
--------------------------------------

**JSONL over SQLite.** The record is a nested document, the access pattern is
append-then-read-sequentially, and the artefact needs to survive being handed
to an auditor who will open it in whatever they have. A single-writer
append-only text file also has a far smaller corruption surface than a
B-tree under a crash. (A SQLite mirror is a reasonable later addition for
indexed querying; it is not what the immutable record should live in.)

**Hash chain.** Each record carries ``prev_hash`` and its own ``record_hash``
over the canonical JSON of its content. Editing, reordering, or deleting any
record breaks every hash after it, so tampering is *detectable* rather than
merely discouraged. This is not a substitute for filesystem permissions or
WORM storage; it is the layer that tells you those failed.

**Durability.** Each record is flushed and ``fsync``-ed before ``log()``
returns. That is slow by design: a decision that is acted on but not durably
recorded is exactly the failure mode an audit trail exists to prevent.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

from agent import AgentOutcome, DecisionSource
from models import RecoveryDecision

AUDIT_SCHEMA_VERSION = 1
GENESIS_HASH = "0" * 64

__all__ = [
    "AUDIT_SCHEMA_VERSION",
    "AuditLogger",
    "ChainVerification",
    "build_confidence_rationale",
    "read_records",
    "verify_chain",
]


def _utc_now() -> str:
    """RFC 3339 UTC timestamp. Audit records are never in local time."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _canonical(payload: Mapping[str, Any]) -> str:
    """Deterministic JSON encoding, so the same content always hashes alike."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _hash_record(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# confidence_rationale
# ---------------------------------------------------------------------------


def _threshold(snapshot: Mapping[str, Any], key: str, default: Any) -> Any:
    return dict(snapshot.get("thresholds") or {}).get(key, default)


def _retry_block(decision: RecoveryDecision) -> dict[str, Any]:
    """The mandate-retry window, or an explicit statement that none was set."""
    schedule = decision.retry_schedule
    if schedule is None:
        return {"scheduled": False}
    return {
        "scheduled": True,
        "strategy": schedule.strategy.value,
        "computed_at": schedule.computed_at.isoformat(),
        "scheduled_for": schedule.scheduled_for.isoformat(),
        "backoff_hours": schedule.backoff_hours,
        "attempt_number": schedule.attempt_number,
        "basis": schedule.basis,
    }


def build_confidence_rationale(outcome: AgentOutcome) -> str:
    """Explain what the decision rests on, in terms a reviewer can check.

    The three tiers have genuinely different epistemic status and the wording
    reflects that. A deterministic rule cites the arithmetic; the model tier
    cites its own calibrated self-report *and* the guardrails it cleared; the
    fallback tier admits it has no judgement at all. Flattening these into one
    reassuring sentence would be the dishonest option.
    """
    txn = outcome.transaction
    snap = outcome.policy_snapshot or {}

    if outcome.source is DecisionSource.POLICY:
        rule = outcome.rule_name or "unnamed_rule"
        if rule == "hard_decline_terminal":
            basis = (
                f"decline_code '{txn.decline_code.value}' is classified HARD in the "
                f"decline taxonomy, so no retry of the stored credential can succeed"
            )
        elif rule == "contact_fatigue_exhausted":
            limit = _threshold(snap, "max_contact_attempts", 3)
            basis = (
                f"contact_attempts={txn.contact_attempts} met or exceeded the fatigue "
                f"ceiling of {limit}"
            )
        elif rule == "high_value_aged_receivable":
            days = _threshold(snap, "aging_days", 14)
            ltv = _threshold(snap, "high_value_ltv", "500")
            basis = (
                f"days_overdue={txn.days_overdue} exceeded {days} AND "
                f"customer_ltv={txn.customer_ltv} exceeded {ltv}"
            )
        elif rule == "unknown_decline_quarantine":
            basis = (
                f"the gateway sent decline code "
                f"{txn.raw_decline_code or txn.decline_code.value!r}, which is not "
                f"in the taxonomy, so its recoverability is unknown and cannot be "
                f"inferred"
            )
        elif rule == "unknown_decline_guard":
            basis = (
                "a configured rule set failed to stop an unclassifiable decline, "
                "and the agent's backstop prevented the model from being asked to "
                "guess at it"
            )
        elif rule == "promise_to_pay_outstanding":
            basis = (
                f"outreach secured a promise to pay on "
                f"{txn.promised_payment_date.isoformat() if txn.promised_payment_date else 'an agreed date'}, "
                f"which has not yet passed, so automated dunning is suspended"
            )
        elif rule == "hard_decline_guard":
            basis = (
                f"a configured rule set failed to stop a "
                f"{txn.decline_type.value} decline, and the agent's backstop "
                f"prevented a retry of a permanently dead credential"
            )
        else:
            basis = f"custom rule '{rule}' matched this transaction"
        return (
            f"CERTAIN (deterministic). Policy rule '{rule}' fired because {basis}. "
            "No model was consulted; the outcome is reproducible from the input row "
            "and the recorded thresholds alone."
        )

    if outcome.source is DecisionSource.FALLBACK:
        return (
            "NONE (degraded). No model judgement was available "
            f"({outcome.error or 'unknown error'}), so the run defaulted to the "
            f"reversible action '{outcome.decision.action_taken.value}'. This row "
            "carries no decision confidence and must be re-adjudicated before any "
            "conclusion is drawn from it."
        )

    envelope = outcome.envelope
    proposal = envelope.proposal if envelope else None
    reported = proposal.confidence.value.upper() if proposal else "UNREPORTED"
    model = (envelope.model if envelope else None) or "unknown-model"
    limit = _threshold(snap, "max_contact_attempts", 3)
    days = _threshold(snap, "aging_days", 14)
    ltv = _threshold(snap, "high_value_ltv", "500")
    return (
        f"{reported} (model self-reported). Proposed by {model} under a JSON schema "
        f"admitting only silent_retry, send_discount, or delay_retry, so no "
        f"policy-owned action was representable. Guardrails cleared before the call: "
        f"decline is SOFT with root cause {txn.decline_root_cause.value}, "
        f"contact_attempts={txn.contact_attempts} < {limit}, and NOT "
        f"(days_overdue={txn.days_overdue} > {days} AND customer_ltv={txn.customer_ltv} "
        f"> {ltv}). Stated basis: "
        f"{proposal.rationale if proposal else 'unavailable'}"
    )


# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------


class AuditLogger:
    """Thread-safe, append-only, hash-chained JSONL audit trail.

    Safe to share across the worker threads of a batch run: the lock serialises
    hash-chain linkage and the write itself, which is what keeps the chain
    consistent under concurrency.

    If the log already exists, the chain is *continued* from its last record
    rather than restarted, so a compliance trail spans runs.
    """

    def __init__(
        self,
        path: str | Path,
        run_id: str | None = None,
        schema_version: int = AUDIT_SCHEMA_VERSION,
        fsync: bool = True,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
        self.schema_version = schema_version
        self._fsync = fsync
        self._lock = threading.Lock()

        self._prev_hash, self._sequence = self._resume()
        self._handle = self.path.open("a", encoding="utf-8")

    def _resume(self) -> tuple[str, int]:
        """Pick up the chain from an existing log, if there is one."""
        if not self.path.exists() or self.path.stat().st_size == 0:
            return GENESIS_HASH, 0
        last = None
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    last = line
        if last is None:
            return GENESIS_HASH, 0
        try:
            record = json.loads(last)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"{self.path} ends with a corrupt record; refusing to append to a "
                "log whose chain cannot be linked"
            ) from exc
        return record["record_hash"], int(record["sequence"])

    # -- writing ----------------------------------------------------------

    def _append(self, content: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._sequence += 1
            content = {
                "schema_version": self.schema_version,
                "sequence": self._sequence,
                "record_id": f"aud_{uuid.uuid4().hex}",
                "run_id": self.run_id,
                "logged_at": _utc_now(),
                "prev_hash": self._prev_hash,
                **content,
            }
            record = {**content, "record_hash": _hash_record(content)}
            self._handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._handle.flush()
            if self._fsync:
                os.fsync(self._handle.fileno())
            self._prev_hash = record["record_hash"]
            return record

    def log(self, outcome: AgentOutcome, row_number: int | None = None) -> dict[str, Any]:
        """Record one adjudicated transaction."""
        txn = outcome.transaction
        decision = outcome.decision
        envelope = outcome.envelope

        llm: dict[str, Any] = {"invoked": envelope is not None}
        if envelope is not None:
            llm.update(
                {
                    "model": envelope.model,
                    # Verbatim model output, retained pre-parse.
                    "raw_json_output": envelope.raw_json,
                    "parsed_output": envelope.proposal.model_dump(mode="json"),
                    "usage": envelope.usage,
                    "latency_ms": round(envelope.latency_ms, 2)
                    if envelope.latency_ms is not None
                    else None,
                    "request_id": envelope.request_id,
                }
            )
        else:
            llm.update(
                {
                    "model": None,
                    "raw_json_output": None,
                    "parsed_output": None,
                    "skip_reason": (
                        "bypassed by policy engine"
                        if outcome.source is DecisionSource.POLICY
                        else "call attempted but failed"
                    ),
                }
            )
        if outcome.error:
            llm["error"] = outcome.error

        return self._append(
            {
                "event": "decision",
                "row_number": row_number,
                "transaction_id": txn.id,
                # decline_type / is_retryable are computed fields on the model,
                # so the dump already carries the derived taxonomy.
                "input": txn.model_dump(mode="json"),
                # Root-cause analysis, promoted to its own block. The values are
                # derived from the decline code, so they cannot drift from it.
                "root_cause_analysis": {
                    "decline_code": txn.decline_code.value,
                    "raw_decline_code": txn.raw_decline_code,
                    "decline_type": txn.decline_type.value,
                    "decline_root_cause": txn.decline_root_cause.value,
                    "is_retryable": txn.is_retryable,
                },
                "retry_sequencing": _retry_block(decision),
                "recovery_status": decision.status.value if decision.status else None,
                "policy": {
                    "rule_fired": outcome.rule_name,
                    "bypassed_llm": outcome.source is DecisionSource.POLICY,
                    "configuration": dict(outcome.policy_snapshot or {}),
                },
                "llm": llm,
                "decision_source": outcome.source.value,
                "chosen_action": decision.action_taken.value,
                "escalated_to_human": decision.escalated_to_human,
                "decision": decision.model_dump(mode="json"),
                "confidence_rationale": build_confidence_rationale(outcome),
            }
        )

    def log_ingest_failure(
        self, row_number: int, raw_row: Mapping[str, Any], error: str
    ) -> dict[str, Any]:
        """Record a row that could not even be parsed into a transaction.

        Dropped rows are the classic silent hole in a reconciliation: the input
        file has 100 rows and the log has 97, with nothing saying why.
        """
        return self._append(
            {
                "event": "ingest_failure",
                "row_number": row_number,
                "transaction_id": raw_row.get("id"),
                "raw_row": dict(raw_row),
                "error": error,
            }
        )

    def log_run_summary(self, summary: Mapping[str, Any]) -> dict[str, Any]:
        """Seal the run with its own totals, so partial logs are recognisable."""
        return self._append({"event": "run_summary", "summary": dict(summary)})

    # -- lifecycle --------------------------------------------------------

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.flush()
            if self._fsync:
                os.fsync(self._handle.fileno())
            self._handle.close()

    def __enter__(self) -> "AuditLogger":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Verification / reading
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChainVerification:
    """Result of walking a log's hash chain."""

    ok: bool
    records: int
    first_bad_sequence: Optional[int] = None
    reason: Optional[str] = None

    def __str__(self) -> str:
        if self.ok:
            return f"chain intact: {self.records} records verified"
        return (
            f"CHAIN BROKEN at sequence {self.first_bad_sequence} "
            f"after {self.records} good records: {self.reason}"
        )


def read_records(path: str | Path) -> Iterator[dict[str, Any]]:
    """Stream records from a log without loading the whole file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def verify_chain(path: str | Path) -> ChainVerification:
    """Walk the hash chain and report the first record that fails to link."""
    prev = GENESIS_HASH
    count = 0
    expected_sequence = 0
    for record in read_records(path):
        expected_sequence += 1
        sequence = record.get("sequence")
        content = {k: v for k, v in record.items() if k != "record_hash"}
        if record.get("prev_hash") != prev:
            return ChainVerification(False, count, sequence, "prev_hash does not match")
        if _hash_record(content) != record.get("record_hash"):
            return ChainVerification(False, count, sequence, "record_hash does not match content")
        if sequence != expected_sequence:
            return ChainVerification(False, count, sequence, "sequence numbers are not contiguous")
        prev = record["record_hash"]
        count += 1
    return ChainVerification(True, count)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Verify and inspect a recovery audit log.")
    parser.add_argument("path", type=Path, help="Path to the JSONL audit log.")
    parser.add_argument("--show", type=int, default=0, help="Pretty-print the first N records.")
    args = parser.parse_args(argv)

    if not args.path.exists():
        print(f"error: {args.path} not found")
        return 2
    result = verify_chain(args.path)
    print(result)
    if args.show:
        for record in list(read_records(args.path))[: args.show]:
            print(json.dumps(record, indent=2))
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
