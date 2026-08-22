#!/usr/bin/env python3
"""Synthetic failed-payment generator for the AI Revenue Recovery system.

Produces a ``failed_payments.csv`` whose columns match :class:`models.FailedTransaction`
exactly, with a controlled soft/hard decline mix (default 70% soft, 30% hard).

Design notes
------------
* **The split is exact, not sampled.** Drawing 100 independent Bernoulli(0.7)
  trials gives a mix with a standard deviation of ~4.6 points, so a "70/30"
  file could easily land at 63/37 and quietly skew every downstream eval. We
  therefore allocate ``round(rows * soft_ratio)`` soft rows up front and
  shuffle afterwards, so ordering carries no signal.
* **Fields are correlated, not independent.** Real dunning data has structure:
  contact attempts track days overdue via the dunning cadence, LTV tracks
  ticket size times tenure, and fraud-flavoured declines skew toward newer
  accounts. Independent draws would make the recovery policy look far easier
  to learn than it is.
* **Every row is validated through the Pydantic model before it is written**,
  so a malformed fixture fails here rather than three modules downstream.

Usage
-----
    python3 data_generator.py                       # 100 rows -> data/failed_payments.csv
    python3 data_generator.py --rows 5000 --seed 7
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from random import Random

from models import (
    DECLINE_TAXONOMY,
    DeclineCode,
    DeclineType,
    FailedTransaction,
)

DEFAULT_ROWS = 100
DEFAULT_SEED = 42
DEFAULT_SOFT_RATIO = 0.70
#: Share of soft declines carrying a promise to pay from prior outreach.
DEFAULT_PROMISE_RATIO = 0.18
DEFAULT_OUTPUT = Path("data") / "failed_payments.csv"


# ---------------------------------------------------------------------------
# Per-code generation profiles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeclineProfile:
    """Shape of the synthetic population for one decline code.

    Attributes
    ----------
    weight:
        Relative frequency of this code *within its own* soft/hard cohort.
    overdue_low, overdue_mode, overdue_high:
        Triangular distribution over ``days_overdue``.
    contact_cadence_days:
        Average days between dunning touches for this code. Aggressive retry
        codes have a tighter cadence; terminal codes are contacted sparingly.
    max_contacts:
        Contact-fatigue ceiling before the workflow stops touching the customer.
    tenure_bias:
        Multiplier on customer tenure. Fraud-flavoured declines skew toward
        newer, lower-LTV accounts; benign ones skew toward established ones.
    """

    weight: float
    overdue_low: int
    overdue_mode: float
    overdue_high: int
    contact_cadence_days: float
    max_contacts: int
    tenure_bias: float = 1.0


# Frequencies approximate published card-network decline mixes: insufficient
# funds and do-not-honor dominate soft declines; expired cards dominate hard ones.
PROFILES: dict[DeclineCode, DeclineProfile] = {
    # -- Soft / retryable --------------------------------------------------
    DeclineCode.INSUFFICIENT_FUNDS: DeclineProfile(
        weight=0.40, overdue_low=0, overdue_mode=6, overdue_high=45,
        contact_cadence_days=4.0, max_contacts=6, tenure_bias=1.0,
    ),
    DeclineCode.DO_NOT_HONOR: DeclineProfile(
        weight=0.22, overdue_low=0, overdue_mode=8, overdue_high=50,
        contact_cadence_days=5.0, max_contacts=6, tenure_bias=1.0,
    ),
    DeclineCode.PROCESSING_ERROR: DeclineProfile(
        weight=0.10, overdue_low=0, overdue_mode=2, overdue_high=20,
        contact_cadence_days=6.0, max_contacts=4, tenure_bias=1.05,
    ),
    DeclineCode.TRY_AGAIN_LATER: DeclineProfile(
        weight=0.08, overdue_low=0, overdue_mode=3, overdue_high=25,
        contact_cadence_days=6.0, max_contacts=4, tenure_bias=1.0,
    ),
    DeclineCode.CARD_VELOCITY_EXCEEDED: DeclineProfile(
        weight=0.07, overdue_low=0, overdue_mode=4, overdue_high=30,
        contact_cadence_days=5.0, max_contacts=5, tenure_bias=1.1,
    ),
    DeclineCode.AUTHENTICATION_REQUIRED: DeclineProfile(
        weight=0.07, overdue_low=0, overdue_mode=5, overdue_high=35,
        contact_cadence_days=4.5, max_contacts=5, tenure_bias=1.0,
    ),
    DeclineCode.ISSUER_NOT_AVAILABLE: DeclineProfile(
        weight=0.04, overdue_low=0, overdue_mode=1, overdue_high=14,
        contact_cadence_days=7.0, max_contacts=3, tenure_bias=1.0,
    ),
    DeclineCode.WITHDRAWAL_COUNT_LIMIT_EXCEEDED: DeclineProfile(
        weight=0.02, overdue_low=0, overdue_mode=4, overdue_high=28,
        contact_cadence_days=5.5, max_contacts=4, tenure_bias=1.05,
    ),
    # -- Hard / terminal ---------------------------------------------------
    DeclineCode.EXPIRED_CARD: DeclineProfile(
        weight=0.38, overdue_low=1, overdue_mode=18, overdue_high=90,
        contact_cadence_days=7.0, max_contacts=5, tenure_bias=1.3,
    ),
    DeclineCode.INVALID_ACCOUNT: DeclineProfile(
        weight=0.15, overdue_low=2, overdue_mode=22, overdue_high=110,
        contact_cadence_days=9.0, max_contacts=4, tenure_bias=0.8,
    ),
    DeclineCode.LOST_CARD: DeclineProfile(
        weight=0.13, overdue_low=1, overdue_mode=14, overdue_high=80,
        contact_cadence_days=8.0, max_contacts=4, tenure_bias=1.1,
    ),
    DeclineCode.STOLEN_CARD: DeclineProfile(
        weight=0.12, overdue_low=1, overdue_mode=12, overdue_high=75,
        contact_cadence_days=10.0, max_contacts=3, tenure_bias=0.7,
    ),
    DeclineCode.REVOKED_AUTHORIZATION: DeclineProfile(
        weight=0.10, overdue_low=3, overdue_mode=25, overdue_high=120,
        contact_cadence_days=9.0, max_contacts=3, tenure_bias=0.9,
    ),
    DeclineCode.FRAUDULENT: DeclineProfile(
        weight=0.07, overdue_low=1, overdue_mode=10, overdue_high=60,
        contact_cadence_days=12.0, max_contacts=2, tenure_bias=0.6,
    ),
    DeclineCode.PICKUP_CARD: DeclineProfile(
        weight=0.05, overdue_low=2, overdue_mode=16, overdue_high=85,
        contact_cadence_days=10.0, max_contacts=3, tenure_bias=0.8,
    ),
}

#: DeclineCode.UNKNOWN is an ingestion sentinel for codes a gateway sent that
#: the taxonomy does not define. It is never *generated*, so it needs no
#: statistical profile -- but every real code still does.
_UNGENERATED_CODES = frozenset({DeclineCode.UNKNOWN})

_missing_profiles = set(DeclineCode) - set(PROFILES) - _UNGENERATED_CODES
if _missing_profiles:  # pragma: no cover - guards developer error
    raise RuntimeError(
        "PROFILES is missing entries for: "
        + ", ".join(sorted(code.value for code in _missing_profiles))
    )

# Monthly subscription price points, weighted toward SMB tiers.
PRICE_POINTS: tuple[tuple[Decimal, float], ...] = (
    (Decimal("9.99"), 0.14),
    (Decimal("19.00"), 0.16),
    (Decimal("29.00"), 0.18),
    (Decimal("49.00"), 0.16),
    (Decimal("99.00"), 0.13),
    (Decimal("149.00"), 0.09),
    (Decimal("299.00"), 0.07),
    (Decimal("499.00"), 0.04),
    (Decimal("999.00"), 0.02),
    (Decimal("2499.00"), 0.01),
)

_CENT = Decimal("0.01")


def _money(value: Decimal | float) -> Decimal:
    """Round to cents the way an accounting ledger would."""
    return Decimal(value).quantize(_CENT, rounding=ROUND_HALF_UP)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def _weighted_codes(rng: Random, codes: list[DeclineCode], count: int) -> list[DeclineCode]:
    """Draw ``count`` codes from ``codes`` using their within-cohort weights."""
    if count == 0:
        return []
    weights = [PROFILES[code].weight for code in codes]
    return rng.choices(codes, weights=weights, k=count)


def _make_transaction_id(rng: Random, seen: set[str]) -> str:
    """Processor-style opaque id, guaranteed unique within a run."""
    while True:
        candidate = f"txn_{rng.getrandbits(48):012x}"
        if candidate not in seen:
            seen.add(candidate)
            return candidate


def _draw_amount(rng: Random) -> Decimal:
    """Pick a subscription price point, with usage-based drift on big tiers."""
    tiers = [tier for tier, _ in PRICE_POINTS]
    weights = [weight for _, weight in PRICE_POINTS]
    amount = rng.choices(tiers, weights=weights, k=1)[0]
    # Enterprise invoices are rarely a clean list price -- add metered overage.
    if amount >= Decimal("299.00") and rng.random() < 0.6:
        amount = _money(amount * Decimal(str(rng.uniform(1.0, 1.45))))
    return _money(amount)


def _draw_days_overdue(rng: Random, profile: DeclineProfile) -> int:
    """Triangular draw, clamped to the model's 0..365 bound."""
    raw = rng.triangular(profile.overdue_low, profile.overdue_high, profile.overdue_mode)
    return max(0, min(365, int(round(raw))))


def _draw_contact_attempts(rng: Random, profile: DeclineProfile, days_overdue: int) -> int:
    """Touches implied by the dunning cadence, with jitter and a fatigue cap.

    A brand-new failure has had no touches yet; from there attempts accrue
    roughly one per cadence window until the fatigue ceiling is reached.
    """
    if days_overdue == 0:
        return 0
    expected = days_overdue / profile.contact_cadence_days
    jittered = expected * rng.uniform(0.55, 1.15)
    attempts = int(jittered)
    # Ensure an aged failure has at least one touch on record ~85% of the time.
    if attempts == 0 and days_overdue >= 3 and rng.random() < 0.85:
        attempts = 1
    return max(0, min(profile.max_contacts, attempts))


def _draw_customer_ltv(rng: Random, rng_amount: Decimal, profile: DeclineProfile) -> Decimal:
    """LTV as realized revenue: ticket size x tenure, plus one-off expansion."""
    tenure_months = max(1.0, rng.lognormvariate(2.15, 0.75) * profile.tenure_bias)
    ltv = Decimal(str(tenure_months)) * rng_amount * Decimal(str(rng.uniform(0.85, 1.25)))
    # ~18% of accounts have bought services/add-ons on top of subscription.
    if rng.random() < 0.18:
        ltv += rng_amount * Decimal(str(rng.uniform(0.5, 4.0)))
    return _money(max(ltv, rng_amount))


def generate_transactions(
    rows: int = DEFAULT_ROWS,
    seed: int = DEFAULT_SEED,
    soft_ratio: float = DEFAULT_SOFT_RATIO,
    promise_ratio: float = DEFAULT_PROMISE_RATIO,
    as_of: date | None = None,
) -> list[FailedTransaction]:
    """Generate a validated, reproducible population of failed transactions.

    Parameters
    ----------
    rows:
        Number of transactions to generate.
    seed:
        PRNG seed. The same seed always yields byte-identical output.
    soft_ratio:
        Target share of soft (actionable) declines, in ``[0, 1]``.
    promise_ratio:
        Share of soft declines where prior outreach secured a promise to pay.
        Roughly half of those promises are dated in the past, so the fixture
        exercises both an outstanding promise and a broken one.
    as_of:
        Reference date promises are generated around. Defaults to today, which
        keeps a freshly generated fixture's promises live.

    Raises
    ------
    ValueError
        If ``rows`` is negative or ``soft_ratio`` falls outside ``[0, 1]``.
    """
    if rows < 0:
        raise ValueError("rows must be non-negative")
    if not 0.0 <= soft_ratio <= 1.0:
        raise ValueError("soft_ratio must be between 0 and 1 inclusive")
    if not 0.0 <= promise_ratio <= 1.0:
        raise ValueError("promise_ratio must be between 0 and 1 inclusive")
    as_of = as_of or date.today()

    rng = Random(seed)

    soft_codes = [c for c, t in DECLINE_TAXONOMY.items() if t is DeclineType.SOFT]
    hard_codes = [c for c, t in DECLINE_TAXONOMY.items() if t is DeclineType.HARD]

    # Exact allocation: the mix is a guarantee of this function, not a sample.
    soft_count = int(round(rows * soft_ratio))
    hard_count = rows - soft_count

    codes = _weighted_codes(rng, soft_codes, soft_count) + _weighted_codes(
        rng, hard_codes, hard_count
    )
    rng.shuffle(codes)  # so row order carries no soft/hard signal

    seen_ids: set[str] = set()
    transactions: list[FailedTransaction] = []
    for code in codes:
        profile = PROFILES[code]
        amount = _draw_amount(rng)
        days_overdue = _draw_days_overdue(rng, profile)
        transactions.append(
            FailedTransaction(
                id=_make_transaction_id(rng, seen_ids),
                amount=amount,
                decline_code=code,
                days_overdue=days_overdue,
                contact_attempts=_draw_contact_attempts(rng, profile, days_overdue),
                customer_ltv=_draw_customer_ltv(rng, amount, profile),
                promised_payment_date=_draw_promise(rng, code, promise_ratio, as_of),
            )
        )
    return transactions


def _draw_promise(
    rng: Random, code: DeclineCode, promise_ratio: float, as_of: date
) -> date | None:
    """Decide whether prior outreach secured a promise to pay, and for when.

    Only soft declines get promises: there is nothing to promise on a card the
    issuer has permanently refused. About half the promises land in the past so
    the fixture covers the broken-promise path as well as the honoured one --
    a corpus where every promise is live would never exercise the branch that
    matters most.
    """
    if DECLINE_TAXONOMY[code] is not DeclineType.SOFT:
        return None
    if rng.random() >= promise_ratio:
        return None
    if rng.random() < 0.5:
        return as_of + timedelta(days=rng.randint(1, 21))  # outstanding
    return as_of - timedelta(days=rng.randint(1, 30))  # already broken


def write_csv(transactions: list[FailedTransaction], output: Path) -> Path:
    """Write transactions to ``output`` (creating parent dirs) and return the path."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FailedTransaction.csv_fieldnames())
        writer.writeheader()
        for transaction in transactions:
            writer.writerow(transaction.to_csv_row())
    return output


# ---------------------------------------------------------------------------
# Reporting / CLI
# ---------------------------------------------------------------------------


def summarize(transactions: list[FailedTransaction]) -> str:
    """Render a human-readable distribution report for the generated file."""
    total = len(transactions)
    if total == 0:
        return "No transactions generated."

    by_type = Counter(t.decline_type for t in transactions)
    by_code = Counter(t.decline_code for t in transactions)
    at_risk = sum(t.amount for t in transactions)
    ltv_at_risk = sum(t.customer_ltv for t in transactions)

    lines = [
        f"Generated {total} failed transactions",
        "",
        "Decline mix",
        "-----------",
    ]
    for decline_type in (DeclineType.SOFT, DeclineType.HARD):
        count = by_type[decline_type]
        label = "actionable" if decline_type is DeclineType.SOFT else "terminal"
        lines.append(
            f"  {decline_type.value:<5} ({label:<10}) {count:>4}  {count / total:>6.1%}"
        )

    lines += ["", "Decline codes", "-------------"]
    for code, count in sorted(by_code.items(), key=lambda kv: (-kv[1], kv[0].value)):
        bar = "#" * max(1, round(count / total * 60))
        lines.append(
            f"  {code.value:<32} {code.decline_type.value:<4} {count:>4} "
            f"{count / total:>6.1%}  {bar}"
        )

    overdue = sorted(t.days_overdue for t in transactions)
    contacts = sorted(t.contact_attempts for t in transactions)
    median = lambda xs: xs[len(xs) // 2]  # noqa: E731 - local, single-use
    lines += [
        "",
        "Portfolio",
        "---------",
        f"  Failed charge value    ${at_risk:>12,.2f}",
        f"  Customer LTV at risk   ${ltv_at_risk:>12,.2f}",
        f"  days_overdue           min {overdue[0]}  median {median(overdue)}  max {overdue[-1]}",
        f"  contact_attempts       min {contacts[0]}  median {median(contacts)}  max {contacts[-1]}",
    ]
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic failed_payments.csv for the recovery pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS, help="Number of rows to generate.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="PRNG seed for reproducibility.")
    parser.add_argument(
        "--promise-ratio", type=float, default=DEFAULT_PROMISE_RATIO,
        help="Share of soft declines carrying a promise to pay from prior outreach.",
    )
    parser.add_argument(
        "--soft-ratio",
        type=float,
        default=DEFAULT_SOFT_RATIO,
        help="Share of soft (actionable) declines.",
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="Destination CSV path."
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Suppress the distribution report."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        transactions = generate_transactions(
            rows=args.rows,
            seed=args.seed,
            soft_ratio=args.soft_ratio,
            promise_ratio=args.promise_ratio,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    path = write_csv(transactions, args.output)
    if not args.quiet:
        print(summarize(transactions))
        print()
    print(f"Wrote {len(transactions)} rows -> {path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
