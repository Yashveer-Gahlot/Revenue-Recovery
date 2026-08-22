#!/usr/bin/env python3
"""ROI evaluation over the recovery audit trail.

Reads the append-only audit log written by :mod:`batch_runner` and reports what
the system did, what it prevented, and what it is *projected* to recover.

On the word "measured"
----------------------
The recovery figure here is **projected, not measured**. It applies fixed
success-rate assumptions (60% on ``silent_retry``, 20% on ``email_for_new_card``)
to the value of the actions taken. No settlement data exists yet -- the
execution layer is mocked, so not one of these charges has actually been
re-presented to an issuer. A number derived from an assumption is a model
output; calling it "measured" would make the report say something it cannot
support, and the first reviewer to ask "measured how?" would find nothing
behind it.

The report is therefore built so the distinction cannot be missed: the
projected column sits beside an empty ``Measured`` column, the assumed rate is
printed on every row that has one, and the assumptions panel states the
coefficients' provenance. When real settlement outcomes land, they populate the
``Measured`` column and the two can finally be compared -- which is the entire
point of keeping them apart now.

Three further honesty constraints shape the numbers:

* **Unmodelled actions contribute zero.** Only two of the six actions carry a
  success-rate assumption, so the projection is a floor over a subset, not a
  forecast of total recovery.
* **Blocked actions are split by basis.** A retry on a hard decline is
  *provably* futile -- the taxonomy guarantees it fails -- so preventing it is
  a demonstrable saving. Halting outreach after three attempts is a policy
  choice whose correctness cannot be proven from this data, and it is labelled
  as such rather than folded into the same total.
* **The report refuses to stand on a broken chain.** Integrity is verified
  before any figure is printed, and a failed check is rendered as a loud banner
  instead of a footnote.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from rich import box
from rich.align import Align
from rich.columns import Columns
from rich.console import Console, Group
from rich.padding import Padding
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from audit import read_records, verify_chain

DEFAULT_LOG = Path("audit") / "recovery_audit.jsonl"
ZERO = Decimal("0.00")

#: Assumed settlement rates by action. These are **inputs to a model**, not
#: observations: they were supplied as planning assumptions and no data in this
#: repository supports or refutes them. Actions absent from this mapping are
#: deliberately unmodelled and contribute zero to the projection.
RECOVERY_MODEL: dict[str, Decimal] = {
    "silent_retry": Decimal("0.60"),
    "email_for_new_card": Decimal("0.20"),
}

#: Actions that explicitly abandon the receivable rather than pursue it.
WRITE_OFF_ACTIONS = frozenset({"halt_and_churn"})

#: Rules whose prevention is provable from the decline taxonomy alone, as
#: opposed to rules that encode a business preference.
PROVABLE_RULES = {
    "hard_decline_terminal": "retry of a permanently dead credential",
    "hard_decline_guard": "retry of a permanently dead credential",
}
POLICY_RULES = {
    "unknown_decline_quarantine": "a guess at an undefined decline code",
    "unknown_decline_guard": "a guess at an undefined decline code",
    "contact_fatigue_exhausted": "a 4th+ contact to a non-responder",
    "high_value_aged_receivable": "an automated touch on a high-value account",
}

# Semantic colours only -- never decoration, and every coloured value is also
# labelled in text so nothing is encoded by colour alone.
C_GOOD = "green"
C_RISK = "bright_white"
C_LOSS = "red"
C_ASSUME = "yellow"
C_HEAD = "bright_cyan"
C_MUTE = "dim"

__all__ = ["ActionRoll", "Evaluation", "evaluate", "load_run", "render", "RECOVERY_MODEL"]


def _money(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _fmt(value: Decimal) -> str:
    return f"${_money(value):,.2f}"


def _clip(text: str, limit: int = 50) -> str:
    """Keep the exception table readable.

    The full, untruncated reason always remains in the audit log; this only
    bounds what the report renders, so one verbose validation error cannot push
    the rest of the table off the screen.
    """
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "\u2026"


def _pct(part: Decimal, whole: Decimal) -> str:
    if whole == 0:
        return "--"
    return f"{(part / whole * 100):.1f}%"


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass
class ActionRoll:
    """Per-action rollup of what was decided and what it is projected to yield."""

    action: str
    count: int = 0
    gross: Decimal = ZERO
    ltv: Decimal = ZERO
    assumed_rate: Optional[Decimal] = None

    @property
    def projected(self) -> Decimal:
        if self.assumed_rate is None:
            return ZERO
        return _money(self.gross * self.assumed_rate)

    @property
    def modelled(self) -> bool:
        return self.assumed_rate is not None


@dataclass
class BlockedRule:
    """One stopping rule's contribution to prevented actions."""

    rule: str
    count: int = 0
    gross: Decimal = ZERO
    provable: bool = False
    prevented: str = ""


@dataclass
class ExceptionRow:
    """A transaction that did not complete a normal adjudication."""

    kind: str
    row_number: Optional[int]
    transaction_id: Optional[str]
    amount: Optional[Decimal]
    detail: str


@dataclass
class Evaluation:
    """Everything the dashboard renders, computed once and rendered purely."""

    log_path: Path
    run_ids: list[str]
    chain_ok: bool
    chain_detail: str
    chain_records: int
    generated_at: str
    transactions: int = 0
    superseded: int = 0
    revenue_at_risk: Decimal = ZERO
    ltv_exposure: Decimal = ZERO
    soft_at_risk: Decimal = ZERO
    hard_at_risk: Decimal = ZERO
    rolls: list[ActionRoll] = field(default_factory=list)
    blocked: list[BlockedRule] = field(default_factory=list)
    exceptions: list[ExceptionRow] = field(default_factory=list)
    by_source: Counter = field(default_factory=Counter)
    by_confidence: Counter = field(default_factory=Counter)
    input_tokens: int = 0
    output_tokens: int = 0

    # -- derived ---------------------------------------------------------

    @property
    def projected_recovery(self) -> Decimal:
        return _money(sum((r.projected for r in self.rolls), ZERO))

    @property
    def modelled_gross(self) -> Decimal:
        return _money(sum((r.gross for r in self.rolls if r.modelled), ZERO))

    @property
    def unmodelled_gross(self) -> Decimal:
        return _money(sum((r.gross for r in self.rolls if not r.modelled), ZERO))

    @property
    def written_off(self) -> Decimal:
        return _money(
            sum((r.gross for r in self.rolls if r.action in WRITE_OFF_ACTIONS), ZERO)
        )

    @property
    def blocked_total(self) -> int:
        return sum(b.count for b in self.blocked)

    @property
    def provable_blocks(self) -> int:
        return sum(b.count for b in self.blocked if b.provable)

    @property
    def provable_block_value(self) -> Decimal:
        return _money(sum((b.gross for b in self.blocked if b.provable), ZERO))


def load_run(
    path: Path, run_id: str | None = None, all_runs: bool = False
) -> tuple[list[dict[str, Any]], list[str]]:
    """Load the records to evaluate.

    Defaults to the most recent run in the log. Evaluating every run by default
    would double-count any transaction adjudicated more than once, which is
    exactly the kind of quiet inflation an ROI report must not have.
    """
    records = list(read_records(path))
    if not records:
        return [], []
    ordered_runs: list[str] = []
    for record in records:
        if record["run_id"] not in ordered_runs:
            ordered_runs.append(record["run_id"])

    if all_runs:
        return records, ordered_runs
    target = run_id or ordered_runs[-1]
    if target not in ordered_runs:
        raise SystemExit(f"error: run_id {target!r} not found in {path}")
    return [r for r in records if r["run_id"] == target], [target]


def evaluate(
    records: Sequence[dict[str, Any]],
    log_path: Path,
    run_ids: Iterable[str],
    chain_ok: bool,
    chain_detail: str,
    chain_records: int = 0,
    model: dict[str, Decimal] | None = None,
) -> Evaluation:
    """Compute every reported figure from audit records alone."""
    model = RECOVERY_MODEL if model is None else model
    evaluation = Evaluation(
        log_path=log_path,
        run_ids=list(run_ids),
        chain_ok=chain_ok,
        chain_detail=chain_detail,
        chain_records=chain_records,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    )

    # Keep the latest record per transaction: a re-adjudicated row must count
    # once, at its final state.
    latest: dict[str, dict[str, Any]] = {}
    for record in records:
        if record.get("event") != "decision":
            continue
        txn_id = record["transaction_id"]
        if txn_id in latest:
            evaluation.superseded += 1
            if record["sequence"] < latest[txn_id]["sequence"]:
                continue
        latest[txn_id] = record

    rolls: dict[str, ActionRoll] = {}
    blocked: dict[str, BlockedRule] = defaultdict(lambda: BlockedRule(rule=""))

    for record in latest.values():
        amount = Decimal(record["input"]["amount"])
        ltv = Decimal(record["input"]["customer_ltv"])
        action = record["chosen_action"]
        source = record["decision_source"]

        evaluation.transactions += 1
        evaluation.revenue_at_risk += amount
        evaluation.ltv_exposure += ltv
        if record["input"]["decline_type"] == "soft":
            evaluation.soft_at_risk += amount
        else:
            evaluation.hard_at_risk += amount
        evaluation.by_source[source] += 1

        roll = rolls.setdefault(action, ActionRoll(action=action, assumed_rate=model.get(action)))
        roll.count += 1
        roll.gross += amount
        roll.ltv += ltv

        rule = record["policy"]["rule_fired"]
        if record["policy"]["bypassed_llm"] and rule:
            entry = blocked[rule]
            entry.rule = rule
            entry.count += 1
            entry.gross += amount
            entry.provable = rule in PROVABLE_RULES
            entry.prevented = PROVABLE_RULES.get(rule) or POLICY_RULES.get(rule, "a discretionary action")

        llm = record.get("llm") or {}
        usage = llm.get("usage") or {}
        evaluation.input_tokens += int(usage.get("input_tokens") or 0)
        evaluation.output_tokens += int(usage.get("output_tokens") or 0)
        parsed = llm.get("parsed_output") or {}
        if parsed.get("confidence"):
            evaluation.by_confidence[parsed["confidence"]] += 1

        if source == "fallback":
            evaluation.exceptions.append(
                ExceptionRow(
                    kind="degraded",
                    row_number=record.get("row_number"),
                    transaction_id=record["transaction_id"],
                    amount=amount,
                    detail=llm.get("error") or "no model judgement available",
                )
            )

    for record in records:
        if record.get("event") == "ingest_failure":
            evaluation.exceptions.append(
                ExceptionRow(
                    kind="unprocessed",
                    row_number=record.get("row_number"),
                    transaction_id=record.get("transaction_id"),
                    amount=None,
                    detail=record.get("error", "row failed schema validation"),
                )
            )

    evaluation.revenue_at_risk = _money(evaluation.revenue_at_risk)
    evaluation.ltv_exposure = _money(evaluation.ltv_exposure)
    evaluation.soft_at_risk = _money(evaluation.soft_at_risk)
    evaluation.hard_at_risk = _money(evaluation.hard_at_risk)
    evaluation.rolls = sorted(rolls.values(), key=lambda r: (-r.gross, r.action))
    evaluation.blocked = sorted(blocked.values(), key=lambda b: (not b.provable, -b.count))
    evaluation.exceptions.sort(key=lambda e: (e.row_number is None, e.row_number or 0))
    return evaluation


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _kpi(label: str, value: str, note: str, colour: str, width: int) -> Panel:
    body = Group(
        Text(value, style=f"bold {colour}"),
        Text(note, style=C_MUTE),
    )
    return Panel(
        body,
        title=Text(label, style=f"bold {C_HEAD}"),
        title_align="left",
        box=box.ROUNDED,
        border_style=C_MUTE,
        width=width,
        padding=(0, 1),
    )


def _header(ev: Evaluation) -> Panel:
    if ev.chain_ok:
        integrity = Text("VERIFIED", style=f"bold {C_GOOD}")
        mark = Text(" [OK] ", style=C_GOOD)
    else:
        integrity = Text("BROKEN", style=f"bold {C_LOSS}")
        mark = Text(" [!!] ", style=f"bold {C_LOSS}")

    line = Text()
    line.append("run ", style=C_MUTE)
    line.append(", ".join(ev.run_ids), style="white")
    line.append("   |   ", style=C_MUTE)
    line.append(f"{ev.transactions}", style="white")
    line.append(" transactions", style=C_MUTE)
    line.append("   |   ", style=C_MUTE)
    line.append("audit chain ", style=C_MUTE)
    line.append_text(integrity)
    line.append_text(mark)
    line.append(f"{ev.chain_records} records", style=C_MUTE)

    return Panel(
        Group(
            Align.center(Text("AI REVENUE RECOVERY  --  ROI EVALUATION", style=f"bold {C_HEAD}")),
            Align.center(line),
            Align.center(
                Text(f"{ev.log_path}  ·  generated {ev.generated_at}", style=C_MUTE)
            ),
        ),
        box=box.DOUBLE,
        border_style=C_HEAD,
        padding=(0, 2),
    )


def _kpi_row(ev: Evaluation, width: int) -> Columns:
    cell = max(24, (width - 6) // 4)
    coverage = _pct(ev.projected_recovery, ev.revenue_at_risk)
    exceptions_colour = C_GOOD if not ev.exceptions else C_LOSS
    return Columns(
        [
            _kpi(
                "REVENUE AT RISK",
                _fmt(ev.revenue_at_risk),
                f"{ev.transactions} failed charges",
                C_RISK,
                cell,
            ),
            _kpi(
                "PROJECTED (MODEL)",
                _fmt(ev.projected_recovery),
                f"{coverage} of risk",
                C_GOOD,
                cell,
            ),
            _kpi(
                "GUARDRAIL BLOCKS",
                f"{ev.blocked_total} actions",
                f"{ev.provable_blocks} provably futile",
                C_ASSUME,
                cell,
            ),
            _kpi(
                "EXCEPTIONS",
                f"{len(ev.exceptions)}",
                "rows needing review",
                exceptions_colour,
                cell,
            ),
        ],
        equal=True,
        expand=False,
    )


def _recovery_table(ev: Evaluation) -> Table:
    table = Table(
        title=Text("RECOVERY MODEL  --  PROJECTED, NOT MEASURED", style=f"bold {C_HEAD}"),
        title_justify="left",
        box=box.SIMPLE_HEAVY,
        border_style=C_MUTE,
        header_style=f"bold {C_HEAD}",
        expand=True,
        pad_edge=False,
    )
    table.add_column("Action", style="white", no_wrap=True)
    table.add_column("Decided by", style=C_MUTE, no_wrap=True)
    table.add_column("Txns", justify="right")
    table.add_column("Gross at risk", justify="right", style=C_RISK)
    table.add_column("Assumed rate", justify="right", style=C_ASSUME)
    table.add_column("Projected recovery", justify="right", style=C_GOOD)
    table.add_column("Measured", justify="right", style=C_MUTE)

    tier = {
        "email_for_new_card": "policy",
        "halt_and_churn": "policy",
        "escalate_to_sales": "policy",
        "halt_for_manual_review": "policy/fallback",
        "silent_retry": "llm",
        "send_discount": "llm",
        "schedule_mandate_retry": "llm",
    }
    for roll in ev.rolls:
        if roll.modelled:
            rate = f"{roll.assumed_rate * 100:.0f}%"
            projected = _fmt(roll.projected)
            projected_style = C_GOOD
        elif roll.action in WRITE_OFF_ACTIONS:
            rate = "written off"
            projected = _fmt(ZERO)
            projected_style = C_LOSS
        else:
            rate = "unmodelled"
            projected = _fmt(ZERO)
            projected_style = C_MUTE
        table.add_row(
            roll.action,
            tier.get(roll.action, "--"),
            str(roll.count),
            _fmt(roll.gross),
            rate,
            Text(projected, style=projected_style),
            "no data",
        )

    table.add_section()
    table.add_row(
        Text("TOTAL", style="bold"),
        "",
        Text(str(ev.transactions), style="bold"),
        Text(_fmt(ev.revenue_at_risk), style=f"bold {C_RISK}"),
        Text(f"{_pct(ev.modelled_gross, ev.revenue_at_risk)} modelled", style=C_ASSUME),
        Text(_fmt(ev.projected_recovery), style=f"bold {C_GOOD}"),
        Text("no data", style=C_MUTE),
    )
    return table


def _blocked_table(ev: Evaluation) -> Table:
    table = Table(
        title=Text("ACTIONS BLOCKED BY STOPPING RULES", style=f"bold {C_HEAD}"),
        title_justify="left",
        box=box.SIMPLE_HEAVY,
        border_style=C_MUTE,
        header_style=f"bold {C_HEAD}",
        expand=True,
        pad_edge=False,
    )
    table.add_column("Stopping rule", style="white", no_wrap=True)
    table.add_column("Blocked", justify="right")
    table.add_column("Value held", justify="right", style=C_RISK)
    table.add_column("Basis", no_wrap=True)
    table.add_column("What it prevented", style=C_MUTE)

    for entry in ev.blocked:
        basis = (
            Text("provable", style=C_GOOD)
            if entry.provable
            else Text("policy choice", style=C_ASSUME)
        )
        table.add_row(
            entry.rule,
            str(entry.count),
            _fmt(entry.gross),
            basis,
            entry.prevented,
        )
    table.add_section()
    table.add_row(
        Text("TOTAL", style="bold"),
        Text(str(ev.blocked_total), style="bold"),
        Text(_fmt(sum((b.gross for b in ev.blocked), ZERO)), style=f"bold {C_RISK}"),
        Text(f"{ev.provable_blocks} provable", style=C_GOOD),
        Text("LLM calls avoided entirely", style=C_MUTE),
    )
    return table


def _exception_table(ev: Evaluation) -> Any:
    if not ev.exceptions:
        return Panel(
            Text(
                f"No processing exceptions. All {ev.transactions} transactions were "
                "adjudicated and durably audited.",
                style=C_GOOD,
            ),
            title=Text("EXCEPTION LIST", style=f"bold {C_HEAD}"),
            title_align="left",
            box=box.ROUNDED,
            border_style=C_MUTE,
            padding=(0, 1),
        )

    table = Table(
        title=Text("EXCEPTION LIST  --  TRANSACTIONS THAT FAILED PROCESSING", style=f"bold {C_LOSS}"),
        title_justify="left",
        box=box.SIMPLE_HEAVY,
        border_style=C_MUTE,
        header_style=f"bold {C_LOSS}",
        expand=True,
        pad_edge=False,
    )
    table.add_column("Row", justify="right", style=C_MUTE)
    table.add_column("Transaction", style="white", no_wrap=True)
    table.add_column("Amount", justify="right", style=C_RISK)
    table.add_column("Type", no_wrap=True)
    table.add_column("Reason / required follow-up", style=C_MUTE)

    for row in ev.exceptions:
        kind = (
            Text("UNPROCESSED", style=f"bold {C_LOSS}")
            if row.kind == "unprocessed"
            else Text("DEGRADED", style=f"bold {C_ASSUME}")
        )
        table.add_row(
            str(row.row_number if row.row_number is not None else "--"),
            row.transaction_id or "(unparseable)",
            _fmt(row.amount) if row.amount is not None else "--",
            kind,
            _clip(row.detail),
        )
    return table


def _assumptions(ev: Evaluation) -> Panel:
    rates = ", ".join(f"{a} {r * 100:.0f}%" for a, r in sorted(RECOVERY_MODEL.items()))
    unmodelled = [r.action for r in ev.rolls if not r.modelled]
    lines = [
        Text.assemble(
            ("Projected, not measured.  ", f"bold {C_ASSUME}"),
            (
                "Every recovery figure applies planning assumptions "
                f"({rates}) to the value of actions taken. The execution layer is "
                "mocked, so no charge has been re-presented and no settlement data "
                "exists. The 'Measured' column stays empty until it does.",
                C_MUTE,
            ),
        ),
        Text.assemble(
            ("Floor, not a forecast.  ", f"bold {C_ASSUME}"),
            (
                f"{len(unmodelled)} of {len(ev.rolls)} actions carry no success-rate "
                f"assumption ({', '.join(unmodelled) or 'none'}) and contribute zero. "
                f"{_fmt(ev.unmodelled_gross)} of gross exposure is therefore excluded "
                "from the projection rather than estimated.",
                C_MUTE,
            ),
        ),
        Text.assemble(
            ("Blocks are not all equal.  ", f"bold {C_ASSUME}"),
            (
                f"{ev.provable_blocks} blocks ({_fmt(ev.provable_block_value)}) prevented "
                "retries the decline taxonomy guarantees would fail -- a demonstrable "
                "saving. The rest encode business preference; whether each was a true "
                "false positive cannot be proven from this data.",
                C_MUTE,
            ),
        ),
        Text.assemble(
            ("Written off on purpose.  ", f"bold {C_LOSS}"),
            (
                f"{_fmt(ev.written_off)} was abandoned by the halt_and_churn rule. It is "
                "counted as revenue at risk and never as recovery.",
                C_MUTE,
            ),
        ),
    ]
    if ev.input_tokens == 0 and ev.output_tokens == 0:
        lines.append(
            Text.assemble(
                ("No cost-avoided claim.  ", f"bold {C_ASSUME}"),
                (
                    f"{ev.by_source.get('policy', 0)} rows bypassed the model, but this run "
                    "carries no token telemetry, so no dollar figure for avoided API "
                    "spend is asserted.",
                    C_MUTE,
                ),
            )
        )
    else:
        lines.append(
            Text.assemble(
                ("Measured API spend.  ", f"bold {C_GOOD}"),
                (
                    f"{ev.input_tokens:,} input / {ev.output_tokens:,} output tokens across "
                    f"{ev.by_source.get('llm', 0)} model calls; "
                    f"{ev.by_source.get('policy', 0)} rows never reached the API.",
                    C_MUTE,
                ),
            )
        )
    lines.append(
        Text.assemble(
            ("Provenance.  ", f"bold {C_HEAD}"),
            (
                f"Every figure is derived from {ev.log_path}, whose hash chain was "
                f"verified before rendering ({ev.chain_detail}). No number here is "
                "entered by hand.",
                C_MUTE,
            ),
        )
    )
    return Panel(
        Group(*lines),
        title=Text("HOW TO READ THESE NUMBERS", style=f"bold {C_ASSUME}"),
        title_align="left",
        box=box.ROUNDED,
        border_style=C_ASSUME,
        padding=(0, 1),
    )


def render(ev: Evaluation, console: Console) -> None:
    """Print the dashboard."""
    if not ev.chain_ok:
        console.print(
            Panel(
                Text(
                    f"AUDIT CHAIN INTEGRITY CHECK FAILED -- {ev.chain_detail}\n"
                    "These figures are derived from a log that cannot be trusted. "
                    "Do not report them.",
                    style=f"bold {C_LOSS}",
                ),
                box=box.DOUBLE,
                border_style=C_LOSS,
                padding=(0, 2),
            )
        )
    console.print(_header(ev))
    console.print(Padding(_kpi_row(ev, console.width), (1, 0, 0, 0)))
    console.print(Padding(_recovery_table(ev), (1, 0, 0, 0)))
    console.print(Padding(_blocked_table(ev), (1, 0, 0, 0)))
    console.print(Padding(_exception_table(ev), (1, 0, 0, 0)))
    console.print(Padding(_assumptions(ev), (1, 0, 1, 0)))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ROI evaluation over the recovery audit trail.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG, help="JSONL audit trail to read.")
    parser.add_argument("--run-id", default=None, help="Evaluate a specific run (default: latest).")
    parser.add_argument(
        "--all-runs", action="store_true",
        help="Aggregate every run, keeping each transaction's latest decision.",
    )
    parser.add_argument("--width", type=int, default=104, help="Console width for rendering.")
    parser.add_argument("--export-svg", type=Path, default=None, help="Also save the report as SVG.")
    parser.add_argument("--export-html", type=Path, default=None, help="Also save the report as HTML.")
    parser.add_argument("--export-text", type=Path, default=None, help="Also save plain text.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.log.exists():
        print(f"error: {args.log} not found -- run batch_runner.py first", file=sys.stderr)
        return 2

    chain = verify_chain(args.log)
    records, run_ids = load_run(args.log, args.run_id, args.all_runs)
    if not records:
        print(f"error: {args.log} contains no records", file=sys.stderr)
        return 2

    evaluation = evaluate(records, args.log, run_ids, chain.ok, str(chain), chain.records)
    record_output = bool(args.export_svg or args.export_html or args.export_text)
    console = Console(width=args.width, record=record_output)
    render(evaluation, console)

    if args.export_svg:
        args.export_svg.parent.mkdir(parents=True, exist_ok=True)
        # clear=False so several export formats can be written from one render.
        console.save_svg(
            str(args.export_svg), title="AI Revenue Recovery - ROI Evaluation", clear=False
        )
        print(f"saved {args.export_svg}")
    if args.export_html:
        args.export_html.parent.mkdir(parents=True, exist_ok=True)
        console.save_html(str(args.export_html), clear=False)
        print(f"saved {args.export_html}")
    if args.export_text:
        args.export_text.parent.mkdir(parents=True, exist_ok=True)
        console.save_text(str(args.export_text), clear=False)
        print(f"saved {args.export_text}")

    return 0 if evaluation.chain_ok else 4


if __name__ == "__main__":
    raise SystemExit(main())
