#!/usr/bin/env python3
"""Adversarial edge-case dataset for the recovery pipeline.

Produces ``data/stress_test.csv``: 25 deliberately dirty rows, each targeting a
specific way real payment data goes wrong. Unlike ``data_generator.py`` these
rows are written as raw text and never pass through Pydantic -- the whole point
is to hand the pipeline input it should refuse or quarantine.

Every case declares its **expected disposition**, and the manifest written
alongside the CSV lets the test suite assert that the pipeline actually behaves
that way. A stress corpus without expected outcomes only proves the code did not
crash; it does not prove the code did the right thing.

Dispositions
------------
``rejected``
    The row must fail schema validation and be logged as an ``ingest_failure``.
    Nothing about it should reach an adjudication.
``quarantined``
    Under lenient ingestion (``--lenient``) the row parses, but its decline code
    is not in the taxonomy, so the policy engine must stop it with
    ``halt_for_manual_review``. Under strict ingestion it is ``rejected``.
``normalised``
    Under lenient ingestion the code is recognisably a known one in disguise --
    wrong case, stray whitespace, or another processor's spelling -- so it is
    resolved to its canonical value and then adjudicated by the ordinary rules.
    Under strict ingestion it is ``rejected``.
``adjudicated``
    The row is hostile but *valid* -- an extreme outlier, not malformed. It must
    be processed normally, because silently dropping a real $100,000 account is
    a worse failure than processing an odd-looking one.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_OUTPUT = Path("data") / "stress_test.csv"
FIELDNAMES = [
    "id",
    "amount",
    "decline_code",
    "days_overdue",
    "contact_attempts",
    "customer_ltv",
]

REJECTED = "rejected"
QUARANTINED = "quarantined"
NORMALISED = "normalised"
ADJUDICATED = "adjudicated"

#: Dispositions that only differ from ``rejected`` when lenient ingestion is on.
LENIENT_ONLY = frozenset({QUARANTINED, NORMALISED})


@dataclass(frozen=True)
class StressCase:
    """One hostile row plus the behaviour it is meant to provoke."""

    name: str
    category: str
    disposition: str
    why: str
    row: dict[str, Any]


def _row(id: str, amount: str, code: str, days: str, attempts: str, ltv: str) -> dict[str, str]:
    return {
        "id": id,
        "amount": amount,
        "decline_code": code,
        "days_overdue": days,
        "contact_attempts": attempts,
        "customer_ltv": ltv,
    }


#: 25 cases. Ordered by category so the CSV reads as a checklist.
STRESS_CASES: tuple[StressCase, ...] = (
    # -- Amount: zero, negative, and non-finite ---------------------------
    StressCase(
        "zero_amount", "amount", REJECTED,
        "A $0.00 charge cannot fail for want of funds; it signals an upstream bug, "
        "and recovering nothing is not an action worth taking.",
        _row("txn_stress000001", "0.00", "insufficient_funds", "3", "0", "250.00"),
    ),
    StressCase(
        "negative_amount", "amount", REJECTED,
        "A negative charge is a refund. Running dunning on a refund would demand "
        "money the merchant owes the customer.",
        _row("txn_stress000002", "-50.00", "insufficient_funds", "3", "0", "250.00"),
    ),
    StressCase(
        "nan_amount", "amount", REJECTED,
        "NaN propagates silently through every sum: one NaN row would make the "
        "entire revenue-at-risk total NaN.",
        _row("txn_stress000003", "NaN", "insufficient_funds", "3", "0", "250.00"),
    ),
    StressCase(
        "infinite_amount", "amount", REJECTED,
        "Infinity passes a naive `> 0` check and then poisons the ROI report with "
        "an unbounded total.",
        _row("txn_stress000004", "Infinity", "do_not_honor", "3", "0", "250.00"),
    ),
    StressCase(
        "exponent_overflow_amount", "amount", REJECTED,
        "1E999 is a finite-looking literal that exceeds Decimal's default context "
        "and would surface as an arithmetic error deep in the report.",
        _row("txn_stress000005", "1E999", "processing_error", "2", "0", "250.00"),
    ),
    StressCase(
        "currency_symbol_amount", "amount", REJECTED,
        "A '$' prefix is the classic export artefact; parsing it loosely invites "
        "locale bugs, so it must be corrected upstream rather than guessed.",
        _row("txn_stress000006", "$49.00", "insufficient_funds", "4", "1", "300.00"),
    ),
    StressCase(
        "comma_grouped_amount", "amount", REJECTED,
        "'1,299.00' is either one thousand two hundred or a CSV quoting failure. "
        "Both readings are plausible, so neither may be assumed.",
        _row("txn_stress000007", "1,299.00", "do_not_honor", "6", "1", "4000.00"),
    ),
    StressCase(
        "blank_amount", "missing", REJECTED,
        "An empty amount is a missing field, not a zero.",
        _row("txn_stress000008", "", "insufficient_funds", "3", "0", "250.00"),
    ),

    # -- Missing / malformed fields ---------------------------------------
    StressCase(
        "blank_ltv", "missing", REJECTED,
        "Missing LTV would silently read as $0 and route a whale to churn.",
        _row("txn_stress000009", "49.00", "insufficient_funds", "3", "0", ""),
    ),
    StressCase(
        "nan_ltv", "missing", REJECTED,
        "NaN LTV defeats the > 500 escalation comparison, which returns False for "
        "NaN, so a high-value account would quietly skip escalation.",
        _row("txn_stress000010", "49.00", "insufficient_funds", "20", "0", "NaN"),
    ),
    StressCase(
        "blank_decline_code", "missing", QUARANTINED,
        "An empty code is unclassifiable. Defaulting it to soft would retry cards "
        "that may be stolen.",
        _row("txn_stress000011", "49.00", "", "3", "0", "250.00"),
    ),
    StressCase(
        "blank_id", "missing", REJECTED,
        "Without an id the decision cannot be tied back to a transaction, which "
        "breaks the audit trail's only join key.",
        _row("", "49.00", "insufficient_funds", "3", "0", "250.00"),
    ),
    StressCase(
        "all_fields_blank", "missing", REJECTED,
        "A wholly empty row: the trailing-newline and partial-export case.",
        _row("", "", "", "", "", ""),
    ),
    StressCase(
        "fractional_days_overdue", "missing", REJECTED,
        "'3.7' days is a float where a day count belongs; truncating vs rounding "
        "changes which side of the 14-day escalation boundary it lands on.",
        _row("txn_stress000014", "49.00", "insufficient_funds", "3.7", "0", "250.00"),
    ),

    # -- Unknown / novel decline codes ------------------------------------
    StressCase(
        "novel_code_fraud_v2", "unknown_code", QUARANTINED,
        "A versioned fraud code the taxonomy has never seen. Treating it as soft "
        "would retry a card the issuer flagged as fraudulent.",
        _row("txn_stress000015", "89.00", "fraud_suspected_v2", "5", "1", "1200.00"),
    ),
    StressCase(
        "novel_code_bank_maintenance", "unknown_code", QUARANTINED,
        "Almost certainly transient, but 'almost certainly' is not a basis for "
        "automated action on someone's money.",
        _row("txn_stress000016", "149.00", "bank_maintenance", "2", "0", "800.00"),
    ),
    StressCase(
        "novel_code_regulatory_hold", "unknown_code", QUARANTINED,
        "A compliance hold may carry legal obligations that no retry policy "
        "should second-guess.",
        _row("txn_stress000017", "2499.00", "regulatory_hold", "30", "0", "60000.00"),
    ),
    StressCase(
        "uppercase_known_code", "unknown_code", NORMALISED,
        "'INSUFFICIENT_FUNDS' is the same code in a different case, so lenient "
        "ingestion folds it to the canonical value and adjudicates it normally "
        "rather than quarantining a code it does in fact know.",
        _row("txn_stress000018", "49.00", "INSUFFICIENT_FUNDS", "3", "0", "250.00"),
    ),
    StressCase(
        "aliased_code_card_expired", "unknown_code", NORMALISED,
        "'card_expired' is another processor's spelling of 'expired_card'. The "
        "alias table resolves it to a HARD decline.",
        _row("txn_stress000019", "39.00", "card_expired", "12", "1", "450.00"),
    ),
    StressCase(
        "aliased_code_account_closed", "unknown_code", NORMALISED,
        "'account_closed' is a synonym for 'invalid_account' -- terminal, and it "
        "must never be retried.",
        _row("txn_stress000020", "59.00", "account_closed", "9", "2", "700.00"),
    ),

    # -- Extreme but valid outliers ---------------------------------------
    StressCase(
        "extreme_ltv_whale", "outlier", ADJUDICATED,
        "A $100,000 LTV account is exactly the row a human must see, not one to "
        "discard for looking unusual.",
        _row("txn_stress000021", "499.00", "insufficient_funds", "21", "1", "100000.00"),
    ),
    StressCase(
        "extreme_overdue_one_year", "outlier", ADJUDICATED,
        "365 days overdue is stale but real; it must age into escalation rather "
        "than error out.",
        _row("txn_stress000022", "79.00", "do_not_honor", "365", "2", "900.00"),
    ),
    StressCase(
        "domain_bound_violation", "outlier", REJECTED,
        "99999 days is 274 years and 999 dunning touches is impossible; both "
        "exceed the schema's domain bounds (365 days, 20 attempts). A row this "
        "corrupt must be rejected rather than allowed to age into escalation on "
        "the strength of a number nobody believes.",
        _row("txn_stress000023", "19.00", "insufficient_funds", "99999", "999", "150.00"),
    ),
    StressCase(
        "inverted_value_ratio", "outlier", ADJUDICATED,
        "A $100,000 charge against a $0.01 LTV inverts every heuristic that "
        "assumes LTV exceeds the charge.",
        _row("txn_stress000024", "100000.00", "do_not_honor", "1", "0", "0.01"),
    ),
    StressCase(
        "csv_injection_id", "outlier", REJECTED,
        "A leading '=' turns the id into a formula when the audit log is opened "
        "in a spreadsheet -- a real exfiltration vector in finance workflows.",
        _row("=cmd|' /C calc'!A0", "49.00", "insufficient_funds", "3", "0", "250.00"),
    ),
)


def write_csv(path: Path, cases: tuple[StressCase, ...] = STRESS_CASES) -> Path:
    """Write the raw rows, bypassing every model in the codebase."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for case in cases:
            writer.writerow(case.row)
    return path


def write_manifest(path: Path, cases: tuple[StressCase, ...] = STRESS_CASES) -> Path:
    """Write the expected disposition of every row, for the test suite."""
    payload = [
        {
            "row_number": i,
            "name": case.name,
            "category": case.category,
            "expected_disposition": case.disposition,
            "why": case.why,
            "id": case.row["id"],
        }
        for i, case in enumerate(cases, start=1)
    ]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def summarise(cases: tuple[StressCase, ...] = STRESS_CASES) -> str:
    from collections import Counter

    by_category = Counter(c.category for c in cases)
    by_disposition = Counter(c.disposition for c in cases)
    lines = [f"{len(cases)} stress cases", "", "  By category"]
    lines += [f"    {k:<14} {v:>3}" for k, v in sorted(by_category.items())]
    lines += ["", "  By expected disposition"]
    lines += [f"    {k:<14} {v:>3}" for k, v in sorted(by_disposition.items())]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the adversarial stress-test dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="CSV to write.")
    parser.add_argument(
        "--manifest", type=Path, default=None,
        help="Expected-disposition manifest (default: alongside the CSV).",
    )
    args = parser.parse_args(argv)

    csv_path = write_csv(args.output)
    manifest_path = write_manifest(args.manifest or args.output.with_suffix(".manifest.json"))

    assert len(STRESS_CASES) == 25, "the suite documents 25 cases"
    names = [c.name for c in STRESS_CASES]
    assert len(set(names)) == len(names), "case names must be unique"

    print(summarise())
    print(f"\nWrote {csv_path.resolve()}")
    print(f"Wrote {manifest_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
