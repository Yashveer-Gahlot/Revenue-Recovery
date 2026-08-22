#!/usr/bin/env python3
"""Interactive demo: watch the recovery pipeline adjudicate a batch live.

This drives the **real** pipeline -- ``batch_runner.run_batch`` with a real
:class:`audit.AuditLogger` behind it -- and subscribes to its per-row events to
render the display. Nothing here re-implements or simulates the decision path,
so what you watch is what the audit log records, and the closing scorecard is
computed by :mod:`evaluator` from that same log rather than from counters kept
in this file.

Status badges
-------------
Every row gets exactly one badge, in this precedence:

``[FAILED/EXCEPTION]`` (red)
    The row never parsed, or it was adjudicated with no model judgement behind
    it. Either way a human must look at it.
``[ESCALATED]`` (magenta)
    Handed to a person on purpose -- an aged high-value receivable, or a
    decline code the taxonomy cannot classify.
``[POLICY BLOCKED]`` (yellow)
    A deterministic stopping rule settled the row and the LLM was never called.
``[LLM RECOVERED]`` (green)
    The model chose a recovery action. Note this counts rows *routed to* a
    recovery action, not money collected -- the execution layer is mocked and
    nothing has been re-presented to an issuer.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Optional

from rich import box
from rich.align import Align
from rich.console import Console, Group
from rich.live import Live
from rich.padding import Padding
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from rich.text import Text

from agent import AgentOutcome, AnthropicDecisionClient, DecisionSource, RecoveryAgent, StubDecisionClient
from audit import AuditLogger, verify_chain
from batch_runner import DEFAULT_INPUT, BatchEvent, BatchReport, iter_rows, run_batch
from evaluator import RECOVERY_MODEL, evaluate, load_run
from models import RecoveryAction

DEFAULT_AUDIT_LOG = Path("audit") / "demo_audit.jsonl"
VISIBLE_ROWS = 14

FAILED = "FAILED/EXCEPTION"
ESCALATED = "ESCALATED"
BLOCKED = "POLICY BLOCKED"
RECOVERED = "LLM RECOVERED"

BADGE_STYLE = {
    FAILED: "bold red",
    ESCALATED: "bold magenta",
    BLOCKED: "bold yellow",
    RECOVERED: "bold green",
}
BADGE_ORDER = (RECOVERED, BLOCKED, ESCALATED, FAILED)

__all__ = ["classify", "DemoRun", "main"]


def classify(event: BatchEvent) -> str:
    """Assign exactly one badge to a processed row.

    Order matters: a degraded row that happens to carry a human-escalating
    action is still an exception first, because the reason it reached a human
    is that the system failed, not that it decided to.
    """
    if event.kind == "ingest_failure":
        return FAILED
    outcome = event.outcome
    assert outcome is not None
    if outcome.source is DecisionSource.FALLBACK:
        return FAILED
    if outcome.decision.escalated_to_human:
        return ESCALATED
    if outcome.source is DecisionSource.POLICY:
        return BLOCKED
    return RECOVERED


def _fmt(value: Decimal) -> str:
    return f"${value:,.2f}"


@dataclass
class DemoRun:
    """Mutable view state driven by batch events."""

    total_rows: int
    rows: list[tuple[str, str, str, str, str, str]] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)
    at_risk: Decimal = Decimal("0.00")
    pacing_s: float = 0.0

    def record(self, event: BatchEvent) -> str:
        badge = classify(event)
        self.counts[badge] += 1
        if event.kind == "ingest_failure":
            self.rows.append(
                (
                    badge,
                    str(event.row_number),
                    (event.transaction_id or "(unparseable)")[:16],
                    "--",
                    "--",
                    (event.error or "row failed validation")[:24],
                )
            )
            return badge

        outcome = event.outcome
        assert outcome is not None
        txn = outcome.transaction
        self.at_risk += txn.amount
        detail = outcome.rule_name or (
            outcome.envelope.proposal.confidence.value + " confidence"
            if outcome.envelope
            else "--"
        )
        self.rows.append(
            (
                badge,
                str(event.row_number),
                txn.id[:16],
                (txn.raw_decline_code or txn.decline_code.value)[:18],
                _fmt(txn.amount),
                f"{outcome.decision.action_taken.value} ({detail})"[:24],
            )
        )
        return badge


def _stream_table(state: DemoRun) -> Table:
    table = Table(
        box=box.SIMPLE_HEAVY,
        border_style="dim",
        header_style="bold bright_cyan",
        pad_edge=False,
    )
    # Widths are fixed and sum to fit a 104-column console, so no column is
    # silently dropped when the natural layout would overflow.
    table.add_column("Status", no_wrap=True, width=19)
    table.add_column("#", justify="right", style="dim", width=4)
    table.add_column("Transaction", no_wrap=True, style="white", width=16)
    table.add_column("Decline code", no_wrap=True, style="dim", width=18)
    table.add_column("Amount", justify="right", style="bright_white", width=11)
    table.add_column("Action taken", no_wrap=True, style="dim", width=24)

    for badge, row_no, txn_id, code, amount, detail in state.rows[-VISIBLE_ROWS:]:
        table.add_row(
            Text(f"[{badge}]", style=BADGE_STYLE[badge]), row_no, txn_id, code, amount, detail
        )
    return table


def _counters(state: DemoRun) -> Table:
    table = Table.grid(padding=(0, 3))
    table.add_row(
        *[
            Text.assemble(
                (f"[{badge}] ", BADGE_STYLE[badge]),
                (str(state.counts.get(badge, 0)), "bold white"),
            )
            for badge in BADGE_ORDER
        ],
        Text.assemble(("at risk ", "dim"), (_fmt(state.at_risk), "bold bright_white")),
    )
    return table


def _scorecard(evaluation, report: BatchReport, state: DemoRun, chain) -> Panel:
    at_risk = evaluation.revenue_at_risk
    recovered = evaluation.projected_recovery
    pct = (recovered / at_risk * 100) if at_risk else Decimal("0")

    headline = Table.grid(padding=(0, 6))
    headline.add_column(justify="center")
    headline.add_column(justify="center")
    headline.add_column(justify="center")
    headline.add_row(
        Text("TOTAL AT RISK", style="bold bright_cyan"),
        Text("TOTAL RECOVERED (projected)", style="bold bright_cyan"),
        Text("RECOVERY RATE", style="bold bright_cyan"),
    )
    headline.add_row(
        Text(_fmt(at_risk), style="bold bright_white"),
        Text(_fmt(recovered), style="bold green"),
        Text(f"{pct:.1f}%", style="bold green"),
    )
    headline.add_row(
        Text(f"{evaluation.transactions} charges", style="dim"),
        Text(
            ", ".join(f"{a} {r * 100:.0f}%" for a, r in sorted(RECOVERY_MODEL.items())),
            style="dim",
        ),
        Text("of revenue at risk", style="dim"),
    )

    breakdown = Table(box=box.SIMPLE, border_style="dim", header_style="bold bright_cyan",
                      expand=True, pad_edge=False)
    breakdown.add_column("Outcome", no_wrap=True)
    breakdown.add_column("Rows", justify="right")
    breakdown.add_column("Share", justify="right", style="dim")
    breakdown.add_column("What it means", style="dim")
    meanings = {
        RECOVERED: "model chose a recovery action (not money collected)",
        BLOCKED: "a stopping rule settled it; no LLM call was made",
        ESCALATED: "handed to a person on purpose",
        FAILED: "unparseable, or decided with no model judgement",
    }
    total = max(state.total_rows, 1)
    for badge in BADGE_ORDER:
        n = state.counts.get(badge, 0)
        breakdown.add_row(
            Text(f"[{badge}]", style=BADGE_STYLE[badge]), str(n), f"{n / total:.0%}", meanings[badge]
        )

    facts = Table.grid(padding=(0, 2))
    facts.add_column(style="dim", no_wrap=True)
    facts.add_column()
    facts.add_row(
        "LLM calls avoided",
        Text(
            f"{evaluation.by_source.get('policy', 0)} of {evaluation.transactions} rows "
            f"({evaluation.by_source.get('policy', 0) / max(evaluation.transactions, 1):.0%}) "
            "never reached the API",
            style="yellow",
        ),
    )
    promises = report.by_status.get("PROMISE_TO_PAY_PENDING", 0)
    if report.by_retry_strategy:
        facts.add_row(
            "Mandate retries",
            Text(
                ", ".join(
                    f"{n}x {s.replace('_', ' ').lower()}"
                    for s, n in report.by_retry_strategy.most_common()
                ),
                style="dim",
            ),
        )
    if promises:
        facts.add_row(
            "Promise to pay",
            Text(
                f"{promises} account(s) PROMISE_TO_PAY_PENDING -- outreach secured a "
                "future payment date, so dunning is suspended until it passes",
                style="magenta",
            ),
        )
    facts.add_row(
        "Written off",
        Text(f"{_fmt(evaluation.written_off)} abandoned by halt_and_churn, never counted as recovery",
             style="red"),
    )
    facts.add_row(
        "Excluded from projection",
        Text(
            f"{_fmt(evaluation.unmodelled_gross)} on actions with no success-rate "
            "assumption -- excluded, not estimated",
            style="dim",
        ),
    )
    facts.add_row(
        "Throughput",
        Text(
            f"{report.processed} rows adjudicated in "
            f"{max(report.elapsed_s - state.pacing_s, 0):.2f}s of compute"
            + (f" (+{state.pacing_s:.1f}s demo pacing)" if state.pacing_s else ""),
            style="dim",
        ),
    )
    facts.add_row(
        "Audit trail",
        Text(
            f"{chain}",
            style="green" if getattr(chain, "ok", False) else "bold red",
        ),
    )

    note = Text(
        "Projected, not measured: rates are planning assumptions applied to actions "
        "taken. The execution layer is mocked, so no charge has been re-presented and "
        "no settlement data exists.",
        style="yellow",
    )

    return Panel(
        Group(
            Align.center(headline),
            Padding(breakdown, (1, 0, 0, 0)),
            Padding(facts, (1, 0, 0, 0)),
            Padding(note, (1, 0, 0, 0)),
        ),
        title=Text("EXECUTIVE ROI SCORECARD", style="bold bright_cyan"),
        title_align="left",
        box=box.DOUBLE,
        border_style="bright_cyan",
        padding=(1, 2),
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live demo of the AI revenue-recovery pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="CSV of failed payments.")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N rows.")
    parser.add_argument(
        "--live", action="store_true",
        help="Call the real Claude API. Without this the demo runs offline with the stub tier.",
    )
    parser.add_argument("--workers", type=int, default=8, help="Concurrent adjudications.")
    parser.add_argument(
        "--delay", type=float, default=0.05,
        help="Presentation pacing per row, in seconds. Real compute is ~1800 rows/s, "
             "too fast to watch; set 0 for true speed.",
    )
    parser.add_argument("--audit-log", type=Path, default=DEFAULT_AUDIT_LOG, help="JSONL audit trail.")
    parser.add_argument(
        "--strict", action="store_true",
        help="Reject unknown decline codes at ingest instead of quarantining them.",
    )
    parser.add_argument(
        "--width", type=int, default=None,
        help="Force console width. Useful for reproducible screenshots; defaults to the terminal.",
    )
    parser.add_argument("--export-svg", type=Path, default=None, help="Save the scorecard as SVG.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    console = Console(width=args.width)

    if not args.input.exists():
        console.print(f"[bold red]error:[/] {args.input} not found -- run data_generator.py first")
        return 2

    rows = list(iter_rows(args.input, args.limit))
    state = DemoRun(total_rows=len(rows))

    client = AnthropicDecisionClient() if args.live else StubDecisionClient()
    mode = "LIVE (Claude API)" if args.live else "OFFLINE (stub decision tier)"

    header = Panel(
        Group(
            Align.center(Text("AI REVENUE RECOVERY  --  LIVE BATCH", style="bold bright_cyan")),
            Align.center(
                Text.assemble(
                    (f"{len(rows)} rows", "white"), ("  |  ", "dim"),
                    (f"{args.workers} workers", "white"), ("  |  ", "dim"),
                    (mode, "white"), ("  |  ", "dim"),
                    ("recovery · root cause · mandate retry", "dim"),
                )
            ),
        ),
        box=box.DOUBLE,
        border_style="bright_cyan",
        padding=(0, 2),
    )
    console.print(header)

    progress = Progress(
        SpinnerColumn(style="bright_cyan"),
        TextColumn("[bright_cyan]Adjudicating"),
        BarColumn(bar_width=40, complete_style="green", finished_style="green"),
        MofNCompleteColumn(),
        TextColumn("[dim]|"),
        TimeElapsedColumn(),
        console=console,
        transient=False,
    )
    task = progress.add_task("batch", total=len(rows))

    agent = RecoveryAgent(decision_client=client)
    with Live(console=console, refresh_per_second=12, transient=False) as live:

        def render() -> Group:
            return Group(progress, Padding(_stream_table(state), (1, 0, 0, 0)), _counters(state))

        def on_event(event: BatchEvent) -> None:
            state.record(event)
            progress.advance(task)
            live.update(render())
            if args.delay:
                time.sleep(args.delay)
                state.pacing_s += args.delay

        live.update(render())
        with AuditLogger(args.audit_log, fsync=False) as audit:
            report = run_batch(
                rows, agent, audit, workers=args.workers,
                lenient=not args.strict, on_event=on_event,
            )
        live.update(render())

    chain = verify_chain(args.audit_log)
    records, run_ids = load_run(args.audit_log)
    evaluation = evaluate(records, args.audit_log, run_ids, chain.ok, str(chain), chain.records)

    scorecard = _scorecard(evaluation, report, state, chain)
    console.print(Padding(scorecard, (1, 0, 1, 0)))

    if args.export_svg:
        args.export_svg.parent.mkdir(parents=True, exist_ok=True)
        recorder = Console(record=True, width=console.width)
        recorder.print(header)
        recorder.print(Padding(_stream_table(state), (1, 0, 0, 0)))
        recorder.print(_counters(state))
        recorder.print(Padding(scorecard, (1, 0, 1, 0)))
        recorder.save_svg(str(args.export_svg), title="AI Revenue Recovery - Live Demo", clear=False)
        console.print(f"[dim]saved {args.export_svg}[/]")

    return 0 if chain.ok else 4


if __name__ == "__main__":
    raise SystemExit(main())
