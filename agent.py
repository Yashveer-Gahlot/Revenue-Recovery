#!/usr/bin/env python3
"""RecoveryAgent: deterministic guardrails first, LLM judgement only where it is safe.

Flow
----
::

    FailedTransaction
           |
           v
    PolicyEngine.evaluate()        hardcoded, ordered, zero-cost, no network
           |             \
    (a rule fires)        (nothing fires: a soft decline inside every guardrail)
           |                          |
           v                          v
    RecoveryDecision          DecisionClient.propose()
                                      |   JSON-schema-constrained output
                                      v
                              RecoveryDecision
           \__________________________/
                       |
                       v
                  execute()          mocked side effects

Why the policy engine runs *before* the model, not as a post-hoc filter:

* **Cost.** On a real dunning queue the majority of rows are settled by three
  rules. Paying per-token to re-derive "a stolen card cannot be retried" is
  pure waste.
* **Safety.** Terminal and human-committing actions -- churning an account,
  paging a salesperson, telling a customer their card is dead -- must be
  decided by code that shows up in a diff and can be unit-tested, not by a
  model's judgement on a given afternoon.
* **Availability.** The queue keeps draining when the API is rate-limited or
  down; only the discretionary tier degrades.
* **Auditability.** "Why did you stop contacting me?" has a rule name and a
  threshold as its answer, not a paragraph of generated prose.

The model's authority is bounded structurally, not by instruction: it answers
under :class:`models.LLMRecoveryProposal`, whose ``action`` field is an enum of
exactly three reversible actions. It cannot return ``halt_and_churn`` because
that string is not in the schema it is decoding against.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from datetime import time as clock_time  # aliased: `time` is the stdlib module here
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional, Protocol, Sequence

from models import (
    LLM_ELIGIBLE_ACTIONS,
    DeclineRootCause,
    DeclineType,
    FailedTransaction,
    LLMAction,
    LLMConfidence,
    LLMRecoveryProposal,
    RecoveryAction,
    RecoveryDecision,
    RetrySchedule,
    RetryStrategy,
)

logger = logging.getLogger("revenue_recovery.agent")

#: The reference date the promise-to-pay rule compares against. PolicyEngine
#: swaps it for the batch's ``as_of`` during evaluation so every row in a run
#: is judged against one instant rather than drifting across a long batch.
_TODAY: "Callable[[], date]" = lambda: datetime.now(timezone.utc).date()

DEFAULT_MODEL = "claude-opus-5"
DEFAULT_MAX_TOKENS = 4096
DEFAULT_EFFORT = "low"  # per-transaction triage; not a reasoning-heavy task

__all__ = [
    "MandateNotRetryable",
    "MandateRetrySequencer",
    "PolicyThresholds",
    "PolicyRule",
    "PolicyVerdict",
    "PolicyEngine",
    "DecisionClient",
    "ProposalEnvelope",
    "AnthropicDecisionClient",
    "StubDecisionClient",
    "LLMDecisionError",
    "DecisionSource",
    "AgentOutcome",
    "RecoveryAgent",
    "ExecutionResult",
    "execute",
]


# ===========================================================================
# Policy engine -- hardcoded stopping rules, evaluated before any LLM call
# ===========================================================================


class MandateNotRetryable(ValueError):
    """Raised when a root cause admits no retry window at all."""


#: Root causes for which re-presenting the same mandate can never work. They
#: are stopped by policy long before the sequencer sees them; the set exists so
#: that a misconfiguration surfaces as a refusal rather than a scheduled retry
#: against a dead credential.
NON_RETRYABLE_CAUSES = frozenset(
    {
        DeclineRootCause.MANDATE_EXPIRED,
        DeclineRootCause.MANDATE_REVOKED,
        DeclineRootCause.CREDENTIAL_COMPROMISED,
        DeclineRootCause.ACCOUNT_CLOSED,
        DeclineRootCause.UNKNOWN,
    }
)


@dataclass(frozen=True)
class MandateRetrySequencer:
    """Computes *when* to re-present a mandate, from the decline's root cause.

    Recoverability decides whether to retry; the root cause decides when. The
    three windows differ by orders of magnitude and getting them wrong is
    expensive in both directions -- retrying an empty account on the same day
    earns a second decline and a second interchange fee, while waiting two
    weeks on a gateway blip loses revenue that was recoverable in minutes.

    ==============================  ==========================================
    Root cause                      Window
    ==============================  ==========================================
    ``PROCESSING_ERROR``            immediate -- our side glitched, re-present
    ``ISSUER_DOWNTIME``             short cooling period; the issuer is down
    ``ISSUER_POLICY_DECLINE``       one-day cooling period
    ``VELOCITY_LIMIT_EXCEEDED``     one-day cooling period; limits reset
    ``INSUFFICIENT_BALANCE``        next payday boundary at 09:00
    ``USER_AUTHENTICATION_FAILED``  authentication window, for the customer
    ==============================  ==========================================

    A live customer promise overrides all of them: if outreach secured a date,
    that date is the window, because re-presenting earlier breaks the agreement
    the outreach just bought.
    """

    #: Days of the month payroll typically lands on.
    salary_days: tuple[int, ...] = (1, 15)
    #: Hour of day (UTC) to re-present on a date-aligned window. Morning
    #: re-presentment gives same-day retries room before the account is spent.
    retry_hour: int = 9
    issuer_downtime_hours: int = 6
    policy_decline_hours: int = 24
    velocity_cooling_hours: int = 24
    authentication_window_hours: int = 48

    def sequence(self, transaction: FailedTransaction, as_of: datetime) -> RetrySchedule:
        """Compute the next retry window for one transaction."""
        as_of = as_of.astimezone(timezone.utc)
        attempt = min(transaction.contact_attempts + 1, 21)

        if transaction.has_live_promise(as_of.date()):
            promised = transaction.promised_payment_date
            assert promised is not None  # narrowed by has_live_promise
            scheduled = max(self._at_retry_hour(promised), as_of)
            return RetrySchedule(
                strategy=RetryStrategy.CUSTOMER_PROMISED_DATE,
                computed_at=as_of,
                scheduled_for=scheduled,
                attempt_number=attempt,
                basis=(
                    f"Customer promised payment on {promised.isoformat()}; re-presenting "
                    f"at {self.retry_hour:02d}:00 UTC that day. Retrying earlier would "
                    "break the agreement the outreach secured."
                ),
            )

        cause = transaction.decline_root_cause
        if cause in NON_RETRYABLE_CAUSES:
            raise MandateNotRetryable(
                f"root cause {cause.value} admits no retry window; the mandate "
                "cannot be re-presented as-is"
            )

        if cause is DeclineRootCause.INSUFFICIENT_BALANCE:
            scheduled = self._next_salary_datetime(as_of)
            return RetrySchedule(
                strategy=RetryStrategy.POST_SALARY_WINDOW,
                computed_at=as_of,
                scheduled_for=scheduled,
                attempt_number=attempt,
                basis=(
                    f"Balance was short, so the account needs funding before a retry "
                    f"can clear. Next payday boundary is day {scheduled.day} at "
                    f"{self.retry_hour:02d}:00 UTC "
                    f"({(scheduled - as_of).days}d out)."
                ),
            )

        hours, strategy, why = {
            DeclineRootCause.PROCESSING_ERROR: (
                0, RetryStrategy.IMMEDIATE,
                "Gateway-side processing error with no issuer involvement; the "
                "mandate is intact, so re-present immediately.",
            ),
            DeclineRootCause.ISSUER_DOWNTIME: (
                self.issuer_downtime_hours, RetryStrategy.COOLING_PERIOD,
                "Issuer was unreachable. Outages typically clear within hours, so "
                "a short cooling period beats both an instant retry and a long wait.",
            ),
            DeclineRootCause.ISSUER_POLICY_DECLINE: (
                self.policy_decline_hours, RetryStrategy.COOLING_PERIOD,
                "Issuer declined on policy rather than funds. These often clear on "
                "the next day's risk window.",
            ),
            DeclineRootCause.VELOCITY_LIMIT_EXCEEDED: (
                self.velocity_cooling_hours, RetryStrategy.COOLING_PERIOD,
                "Card velocity limit hit. Limits reset on a daily cycle, so retrying "
                "sooner is guaranteed to be declined again.",
            ),
            DeclineRootCause.USER_AUTHENTICATION_FAILED: (
                self.authentication_window_hours, RetryStrategy.POST_AUTHENTICATION_WINDOW,
                "Requires the customer to complete authentication. The window gives "
                "outreach time to land before the mandate is re-presented.",
            ),
        }[cause]

        return RetrySchedule(
            strategy=strategy,
            computed_at=as_of,
            scheduled_for=as_of + timedelta(hours=hours),
            attempt_number=attempt,
            basis=f"{why} Backoff: {hours}h.",
        )

    def _at_retry_hour(self, day: date) -> datetime:
        return datetime.combine(day, clock_time(self.retry_hour), tzinfo=timezone.utc)

    def _next_salary_datetime(self, as_of: datetime) -> datetime:
        """The next payroll boundary strictly after ``as_of``."""
        for offset in range(0, 40):
            candidate_day = (as_of + timedelta(days=offset)).date()
            if candidate_day.day in self.salary_days:
                candidate = self._at_retry_hour(candidate_day)
                if candidate > as_of:
                    return candidate
        raise MandateNotRetryable(  # pragma: no cover - unreachable for sane salary_days
            f"no payday boundary found within 40 days of {as_of.isoformat()}"
        )


@dataclass(frozen=True)
class PolicyThresholds:
    """Tunable constants for the guardrails.

    These are the numbers finance will argue about; keeping them in one frozen
    object means they can be A/B tested or loaded per-segment without touching
    rule logic.
    """

    #: Contact-fatigue ceiling. At or above this many touches we stop.
    max_contact_attempts: int = 3
    #: A receivable older than this is "aged" for escalation purposes.
    aging_days: int = 14
    #: LTV above which an account is worth a human's time.
    high_value_ltv: Decimal = Decimal("500")


@dataclass(frozen=True)
class PolicyRule:
    """One hardcoded stopping rule.

    Rules are data rather than a chain of ``if``/``elif`` so that precedence is
    an inspectable list, each rule can be unit-tested in isolation, and the
    firing rule's ``name`` can be written into the audit log.
    """

    name: str
    action: RecoveryAction
    escalated_to_human: bool
    matches: Callable[[FailedTransaction, PolicyThresholds], bool]
    explain: Callable[[FailedTransaction, PolicyThresholds], str]
    #: Builds the retry window for rules whose action schedules one. Only
    #: SCHEDULE_MANDATE_RETRY rules set this; the decision model rejects a
    #: schedule attached to any other action.
    schedule: Optional[Callable[[FailedTransaction, datetime], RetrySchedule]] = None


@dataclass(frozen=True)
class PolicyVerdict:
    """Result of running the guardrails over one transaction."""

    decision: Optional[RecoveryDecision]
    rule_name: Optional[str]

    @property
    def handled(self) -> bool:
        """True when a rule fired and the LLM must be bypassed entirely."""
        return self.decision is not None


def _rule_unknown_decline() -> PolicyRule:
    return PolicyRule(
        name="unknown_decline_quarantine",
        action=RecoveryAction.HALT_FOR_MANUAL_REVIEW,
        escalated_to_human=True,
        matches=lambda txn, _: txn.decline_type is DeclineType.UNKNOWN,
        explain=lambda txn, _: (
            f"Gateway sent decline code "
            f"{txn.raw_decline_code or txn.decline_code.value!r}, which is not in "
            f"the taxonomy. Guessing its class either retries a possibly dead or "
            f"fraudulent credential or tells a customer with a good card that it "
            f"is dead, so the row stops for a human. "
            f"${txn.amount:,.2f} charge, ${txn.customer_ltv:,.2f} LTV."
        ),
    )


def _rule_hard_decline() -> PolicyRule:
    return PolicyRule(
        name="hard_decline_terminal",
        action=RecoveryAction.EMAIL_FOR_NEW_CARD,
        escalated_to_human=False,
        matches=lambda txn, _: txn.decline_type is DeclineType.HARD,
        explain=lambda txn, _: (
            f"Hard decline ({txn.decline_code.value}): the stored credential is "
            f"permanently unusable, so no retry can succeed. Requesting a new "
            f"payment method is the only path to recovery. "
            f"${txn.customer_ltv:,.2f} LTV at risk on a ${txn.amount:,.2f} charge."
        ),
    )


def _rule_promise_to_pay(sequencer: MandateRetrySequencer | None = None) -> PolicyRule:
    seq = sequencer or MandateRetrySequencer()
    return PolicyRule(
        name="promise_to_pay_outstanding",
        action=RecoveryAction.SCHEDULE_MANDATE_RETRY,
        escalated_to_human=False,
        matches=lambda txn, _: txn.has_live_promise(_TODAY()),
        explain=lambda txn, _: (
            f"Outreach secured a promise to pay on "
            f"{txn.promised_payment_date.isoformat() if txn.promised_payment_date else 'an agreed date'}, "
            f"which has not yet passed. Automated dunning is suspended and the "
            f"mandate is scheduled for that date: contacting or re-presenting "
            f"earlier breaks the agreement the outreach just bought, and is the "
            f"single most avoidable way to turn a recoverable account into a "
            f"complaint. ${txn.amount:,.2f} charge, ${txn.customer_ltv:,.2f} LTV."
        ),
        schedule=seq.sequence,
    )


def _rule_contact_fatigue() -> PolicyRule:
    return PolicyRule(
        name="contact_fatigue_exhausted",
        action=RecoveryAction.HALT_AND_CHURN,
        escalated_to_human=False,
        matches=lambda txn, th: txn.contact_attempts >= th.max_contact_attempts,
        explain=lambda txn, th: (
            f"Contact attempts ({txn.contact_attempts}) have reached the "
            f"fatigue ceiling of {th.max_contact_attempts}. Further outreach "
            f"damages the relationship and risks spam classification; halting "
            f"dunning and marking the account for churn after "
            f"{txn.days_overdue} days overdue."
        ),
    )


def _rule_high_value_aged() -> PolicyRule:
    return PolicyRule(
        name="high_value_aged_receivable",
        action=RecoveryAction.ESCALATE_TO_SALES,
        escalated_to_human=True,
        matches=lambda txn, th: (
            txn.days_overdue > th.aging_days and txn.customer_ltv > th.high_value_ltv
        ),
        explain=lambda txn, th: (
            f"Aged receivable ({txn.days_overdue} days > {th.aging_days}) on a "
            f"high-value account (${txn.customer_ltv:,.2f} LTV > "
            f"${th.high_value_ltv:,.2f}). Automated dunning has had its window; "
            f"a human owner recovers more value than another retry."
        ),
    )


class PolicyEngine:
    """Deterministic guardrails that run before -- and can veto -- the LLM.

    Rules are evaluated **in order and the first match wins**. The default
    order is:

    0. ``unknown_decline_quarantine`` -- a code absent from the taxonomy
       returns ``halt_for_manual_review``. It runs first because an
       unclassifiable code must not be routed by any rule that assumes it knows
       whether the credential is alive.
    1. ``hard_decline_terminal`` -- any hard decline returns
       ``email_for_new_card`` and bypasses the model.
    2. ``contact_fatigue_exhausted`` -- ``contact_attempts >= 3`` returns
       ``halt_and_churn``.
    3. ``high_value_aged_receivable`` -- ``days_overdue > 14`` **and**
       ``customer_ltv > 500`` returns ``escalate_to_sales``.

    Note the interaction between rules 2 and 3: a high-LTV, aged account that
    has already been contacted three times is churned rather than escalated,
    because fatigue is checked first. That is a real business trade-off, not an
    accident -- swap the tuple order (or pass a custom ``rules``) if the
    revenue team would rather have a human look at every high-value account
    before it is written off.

    Anything that survives all three rules is, by construction, a soft decline
    with fewer than three touches that is either recent or low-value: exactly
    the discretionary zone where an LLM's judgement is worth its cost.
    """

    def __init__(
        self,
        thresholds: PolicyThresholds | None = None,
        rules: Sequence[PolicyRule] | None = None,
        sequencer: MandateRetrySequencer | None = None,
    ) -> None:
        self.thresholds = thresholds or PolicyThresholds()
        self.sequencer = sequencer or MandateRetrySequencer()
        self.rules: tuple[PolicyRule, ...] = tuple(
            rules
            if rules is not None
            else (
                _rule_unknown_decline(),
                _rule_hard_decline(),
                _rule_promise_to_pay(self.sequencer),
                _rule_contact_fatigue(),
                _rule_high_value_aged(),
            )
        )

    def snapshot(self) -> dict[str, object]:
        """The engine's configuration at decision time, for the audit record.

        An audit trail that cannot say which thresholds were in force when a
        decision was made cannot answer the only question that matters during
        a review a year later.
        """
        return {
            "rules_in_order": [rule.name for rule in self.rules],
            "thresholds": {
                "max_contact_attempts": self.thresholds.max_contact_attempts,
                "aging_days": self.thresholds.aging_days,
                "high_value_ltv": str(self.thresholds.high_value_ltv),
            },
            "retry_sequencer": {
                "salary_days": list(self.sequencer.salary_days),
                "retry_hour_utc": self.sequencer.retry_hour,
                "issuer_downtime_hours": self.sequencer.issuer_downtime_hours,
                "policy_decline_hours": self.sequencer.policy_decline_hours,
                "velocity_cooling_hours": self.sequencer.velocity_cooling_hours,
                "authentication_window_hours": self.sequencer.authentication_window_hours,
            },
        }

    def evaluate(
        self, transaction: FailedTransaction, as_of: datetime | None = None
    ) -> PolicyVerdict:
        """Return the first firing rule's decision, or an unhandled verdict.

        ``as_of`` is the reference instant for any date-sensitive rule. It is
        passed in rather than read from the clock so a long batch judges every
        row against the same moment, and so tests are deterministic.
        """
        global _TODAY
        as_of = (as_of or datetime.now(timezone.utc)).astimezone(timezone.utc)
        previous, _TODAY = _TODAY, lambda: as_of.date()
        try:
            return self._evaluate(transaction, as_of)
        finally:
            _TODAY = previous

    def _evaluate(self, transaction: FailedTransaction, as_of: datetime) -> PolicyVerdict:
        for rule in self.rules:
            if rule.matches(transaction, self.thresholds):
                decision = RecoveryDecision(
                    transaction_id=transaction.id,
                    action_taken=rule.action,
                    rationale=f"[policy:{rule.name}] "
                    + rule.explain(transaction, self.thresholds),
                    escalated_to_human=rule.escalated_to_human,
                    retry_schedule=rule.schedule(transaction, as_of) if rule.schedule else None,
                )
                logger.debug("policy rule %s fired for %s", rule.name, transaction.id)
                return PolicyVerdict(decision=decision, rule_name=rule.name)
        return PolicyVerdict(decision=None, rule_name=None)


# ===========================================================================
# LLM tier -- structured output over a deliberately narrow schema
# ===========================================================================

SYSTEM_PROMPT = """\
You are the discretionary tier of a subscription revenue-recovery system that \
handles failed-subscription recovery, root-cause analysis, and mandate retry \
sequencing.

A deterministic policy engine has already run and has NOT resolved this case. \
That means the following are guaranteed true and must not be re-litigated:
- The decline is SOFT (transient). The card is valid and a retry can succeed.
- The customer has been contacted fewer than 3 times.
- The account is not simultaneously aged (>14 days overdue) and high-value (>$500 LTV).

Choose exactly one action:

- silent_retry: re-present the card now with no customer contact. Best for very \
recent failures and transient gateway/issuer errors, where the friction of \
contacting the customer buys nothing.
- schedule_mandate_retry: hand the mandate to the retry sequencer, which computes \
a backoff window from the decline's root cause -- the next payday boundary for an \
empty balance, a cooling period after an issuer limit, or an authentication \
window. Best wherever an immediate retry would just earn a second decline and \
another interchange fee. You choose the action; the window is computed \
deterministically, so you do not need to reason about dates.
- send_discount: offer a one-time discount to convert the payment. This spends \
real margin, so reserve it for accounts whose lifetime value justifies the \
concession or that show genuine churn risk -- not as a default sweetener.

Weigh the failed amount against the customer's LTV: a small charge on a valuable \
account is worth patience, while a large charge on a thin account is not worth \
discounting. Each prior contact attempt raises the cost of another touch.

Give a rationale of one or two sentences that cites the specific signals you \
used. Write it for a finance reviewer reading an audit log, not for the customer.

Also report your confidence. Be calibrated rather than reassuring: say "high" only \
when the signals point one way with no material counter-argument, "medium" when \
another action is genuinely defensible, and "low" when the signals are thin or \
conflict. A "low" row is a request for a human to look, and reporting it honestly \
is more useful than appearing certain.\
"""


def render_transaction(transaction: FailedTransaction) -> str:
    """Render a transaction as the deterministic user-turn payload.

    Deterministic field order keeps the request prefix stable, which is what
    makes prompt caching possible if the system prompt later grows past the
    cacheable minimum.
    """
    return (
        "Failed transaction awaiting a recovery action:\n"
        f"- transaction_id: {transaction.id}\n"
        f"- amount: ${transaction.amount:,.2f}\n"
        f"- decline_code: {transaction.decline_code.value} "
        f"({transaction.decline_type.value} decline)\n"
        f"- days_overdue: {transaction.days_overdue}\n"
        f"- contact_attempts: {transaction.contact_attempts}\n"
        f"- customer_ltv: ${transaction.customer_ltv:,.2f}\n"
        f"- root_cause: {transaction.decline_root_cause.value}\n"
        f"- ltv_to_amount_ratio: {transaction.ltv_to_amount_ratio:.1f}x"
    )


class LLMDecisionError(RuntimeError):
    """Raised when the discretionary tier cannot produce a usable proposal."""


@dataclass(frozen=True)
class ProposalEnvelope:
    """A proposal plus everything an auditor needs to reconstruct the call.

    The envelope exists because ``raw_json`` -- the exact text the model
    emitted -- is destroyed by parsing, and a financial audit trail has to
    retain the original artefact, not only our interpretation of it. Returning
    it (rather than stashing it on the client) also keeps the client safe to
    share across threads.
    """

    proposal: LLMRecoveryProposal
    raw_json: Optional[str] = None
    model: Optional[str] = None
    usage: Optional[dict] = None
    latency_ms: Optional[float] = None
    request_id: Optional[str] = None


class DecisionClient(Protocol):
    """Anything that can propose an action for a guardrail-cleared transaction."""

    def propose(self, transaction: FailedTransaction) -> ProposalEnvelope: ...


class AnthropicDecisionClient:
    """Calls Claude with a JSON-schema-constrained response.

    ``messages.parse`` sends :class:`models.LLMRecoveryProposal` as the response
    schema and returns a validated instance, so an unparseable or off-vocabulary
    answer is impossible by construction rather than something we defend against
    with retries and regex.
    """

    def __init__(
        self,
        client: object | None = None,
        model: str = DEFAULT_MODEL,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        effort: str = DEFAULT_EFFORT,
    ) -> None:
        if client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - environment issue
                raise LLMDecisionError(
                    "the 'anthropic' package is required for live decisions; "
                    "install it or pass an explicit client / use --offline"
                ) from exc
            # Resolves ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, or an
            # `ant auth login` profile -- do not hardcode a key.
            client = anthropic.Anthropic()
        self._client = client
        self._model = model
        self._max_tokens = max_tokens
        self._effort = effort

    def propose(self, transaction: FailedTransaction) -> ProposalEnvelope:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - environment issue
            raise LLMDecisionError("the 'anthropic' package is not installed") from exc

        started = time.perf_counter()
        try:
            response = self._client.messages.parse(
                model=self._model,
                max_tokens=self._max_tokens,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": render_transaction(transaction)}],
                output_config={"effort": self._effort},
                output_format=LLMRecoveryProposal,
            )
        # Most specific first: a 404 is a bad model id and will never succeed,
        # while 429/5xx/connection errors are worth a caller-level retry.
        except anthropic.NotFoundError as exc:
            raise LLMDecisionError(f"unknown model {self._model!r}: {exc}") from exc
        except anthropic.AuthenticationError as exc:
            raise LLMDecisionError(f"authentication failed: {exc}") from exc
        except anthropic.RateLimitError as exc:
            raise LLMDecisionError(f"rate limited: {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMDecisionError(f"API error {exc.status_code}: {exc}") from exc
        except anthropic.APIConnectionError as exc:
            # APITimeoutError subclasses this, so timeouts land here too.
            raise LLMDecisionError(f"connection error: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - nothing may escape unwrapped
            # A malformed response that fails schema validation surfaces here.
            # The caller's contract is "raises LLMDecisionError or returns a
            # valid envelope"; letting anything else through would make the
            # degraded path depend on the SDK's internal exception taxonomy.
            raise LLMDecisionError(f"{type(exc).__name__}: {exc}") from exc

        latency_ms = (time.perf_counter() - started) * 1000

        if response.stop_reason == "refusal":
            raise LLMDecisionError("model refused to answer this transaction")
        proposal = response.parsed_output
        if proposal is None:
            raise LLMDecisionError(
                f"model returned no parseable output (stop_reason={response.stop_reason})"
            )

        # The exact bytes the model produced, kept verbatim for the audit log.
        # Skip thinking blocks; the JSON lives in the first text block.
        raw_json = next(
            (b.text for b in response.content if getattr(b, "type", None) == "text"), None
        )
        usage = None
        if getattr(response, "usage", None) is not None:
            try:
                usage = response.usage.model_dump(mode="json", exclude_none=True)
            except AttributeError:  # pragma: no cover - non-pydantic stand-in
                usage = None

        return ProposalEnvelope(
            proposal=proposal,
            raw_json=raw_json,
            model=getattr(response, "model", self._model),
            usage=usage,
            latency_ms=latency_ms,
            request_id=getattr(response, "_request_id", None),
        )


class StubDecisionClient:
    """Offline stand-in for the discretionary tier.

    Not a model and not a fallback path -- it exists so the pipeline, the CLI,
    and the tests can run end-to-end without network access or credentials.
    Its heuristics mirror the guidance in :data:`SYSTEM_PROMPT` closely enough
    to exercise every branch.
    """

    MODEL_ID = "stub://deterministic"

    def propose(self, transaction: FailedTransaction) -> ProposalEnvelope:
        started = time.perf_counter()
        proposal = self._heuristic(transaction)
        return ProposalEnvelope(
            proposal=proposal,
            raw_json=proposal.model_dump_json(),
            model=self.MODEL_ID,
            usage=None,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    def _heuristic(self, transaction: FailedTransaction) -> LLMRecoveryProposal:
        code = transaction.decline_code.value
        if transaction.days_overdue <= 2 and transaction.contact_attempts == 0:
            return LLMRecoveryProposal(
                action=LLMAction.SILENT_RETRY,
                confidence=LLMConfidence.HIGH,
                rationale=(
                    f"[stub] Failure is {transaction.days_overdue} day(s) old with no "
                    f"contact yet; a transient {code} is most cheaply resolved by "
                    "re-presenting immediately rather than involving the customer."
                ),
            )
        if transaction.customer_ltv >= Decimal("1500") and transaction.contact_attempts >= 2:
            return LLMRecoveryProposal(
                action=LLMAction.SEND_DISCOUNT,
                confidence=LLMConfidence.MEDIUM,
                rationale=(
                    f"[stub] ${transaction.customer_ltv:,.2f} LTV with "
                    f"{transaction.contact_attempts} unanswered touches signals churn "
                    f"risk; a one-time concession on ${transaction.amount:,.2f} is "
                    "cheaper than losing the account."
                ),
            )
        return LLMRecoveryProposal(
            action=LLMAction.SCHEDULE_MANDATE_RETRY,
            confidence=LLMConfidence.MEDIUM,
            rationale=(
                f"[stub] {code} after {transaction.days_overdue} days suggests a "
                "funding-timing problem; waiting for the next payday window beats "
                "spending another decline on an immediate retry."
            ),
        )


# ===========================================================================
# Agent
# ===========================================================================


class DecisionSource(str, Enum):
    """Which tier produced a decision (for metrics and audit)."""

    POLICY = "policy"
    LLM = "llm"
    FALLBACK = "fallback"


@dataclass(frozen=True)
class AgentOutcome:
    """A decision plus the provenance a reviewer needs to trust it."""

    transaction: FailedTransaction
    decision: RecoveryDecision
    source: DecisionSource
    rule_name: Optional[str] = None
    error: Optional[str] = None
    envelope: Optional[ProposalEnvelope] = None
    policy_snapshot: Mapping[str, object] = field(default_factory=dict)


class RecoveryAgent:
    """Adjudicates failed transactions: guardrails first, model second."""

    def __init__(
        self,
        policy: PolicyEngine | None = None,
        decision_client: DecisionClient | None = None,
        fallback_action: RecoveryAction = RecoveryAction.HALT_FOR_MANUAL_REVIEW,
    ) -> None:
        self.policy = policy or PolicyEngine()
        self._decision_client = decision_client
        self._fallback_action = fallback_action
        # Guards lazy client construction: batch runners call adjudicate() from
        # several threads, and two of them racing here would build two clients.
        self._client_lock = threading.Lock()

    @property
    def decision_client(self) -> DecisionClient:
        """The discretionary tier, constructed lazily.

        Lazy construction means a queue whose rows are all resolved by policy
        never builds an API client or requires credentials to exist.
        """
        with self._client_lock:
            if self._decision_client is None:
                self._decision_client = AnthropicDecisionClient()
            return self._decision_client

    def adjudicate(
        self, transaction: FailedTransaction, as_of: datetime | None = None
    ) -> AgentOutcome:
        """Decide one transaction and report which tier decided it.

        ``as_of`` anchors every date-sensitive rule and every computed retry
        window, so a batch that takes minutes to drain still judges all of its
        rows against one instant.
        """
        as_of = (as_of or datetime.now(timezone.utc)).astimezone(timezone.utc)
        snapshot = self.policy.snapshot()
        verdict = self.policy.evaluate(transaction, as_of)
        if verdict.handled:
            assert verdict.decision is not None  # narrowed by .handled
            return AgentOutcome(
                transaction=transaction,
                decision=verdict.decision,
                source=DecisionSource.POLICY,
                rule_name=verdict.rule_name,
                policy_snapshot=snapshot,
            )

        # Defence in depth: the default rules make this unreachable, but a
        # custom rule set must never leak a dead credential to the model.
        if transaction.decline_type is not DeclineType.SOFT:
            hard = transaction.decline_type is DeclineType.HARD
            logger.warning(
                "custom policy let a %s decline reach the LLM tier; forcing %s for %s",
                transaction.decline_type.value,
                "email_for_new_card" if hard else "halt_for_manual_review",
                transaction.id,
            )
            return AgentOutcome(
                transaction=transaction,
                decision=RecoveryDecision(
                    transaction_id=transaction.id,
                    action_taken=(
                        RecoveryAction.EMAIL_FOR_NEW_CARD
                        if hard
                        else RecoveryAction.HALT_FOR_MANUAL_REVIEW
                    ),
                    rationale=(
                        "[guard] Hard decline reached the discretionary tier; "
                        "retrying a permanently dead credential is never valid, "
                        "so a new payment method was requested instead."
                        if hard
                        else "[guard] Unclassifiable decline reached the "
                        "discretionary tier; the model must not be asked to guess "
                        "at a code the taxonomy does not define, so the row stops "
                        "for a human."
                    ),
                    escalated_to_human=not hard,
                ),
                source=DecisionSource.POLICY,
                rule_name="hard_decline_guard" if hard else "unknown_decline_guard",
                policy_snapshot=snapshot,
            )

        try:
            envelope = self.decision_client.propose(transaction)
        except LLMDecisionError as exc:
            logger.warning("LLM tier unavailable for %s: %s", transaction.id, exc)
            return self.fallback_outcome(transaction, str(exc), snapshot)
        except Exception as exc:  # noqa: BLE001 - a client bug must not kill the batch
            logger.exception("unexpected decision-client failure for %s", transaction.id)
            return self.fallback_outcome(
                transaction, f"{type(exc).__name__}: {exc}", snapshot
            )

        proposal = envelope.proposal
        action = proposal.action.to_recovery_action()
        if action not in LLM_ELIGIBLE_ACTIONS:  # pragma: no cover - schema-enforced
            logger.error("LLM returned out-of-vocabulary action %s", action)
            return self.fallback_outcome(
                transaction, f"model returned ineligible action {action.value}", snapshot
            )

        # The model picks the action; the window is computed deterministically
        # from the root cause. Dates are exactly the kind of arithmetic a model
        # should not be doing, and a wrong one silently re-presents at the worst
        # possible moment.
        schedule = None
        if action is RecoveryAction.SCHEDULE_MANDATE_RETRY:
            try:
                schedule = self.policy.sequencer.sequence(transaction, as_of)
            except MandateNotRetryable as exc:
                logger.warning("sequencer refused a retry for %s: %s", transaction.id, exc)
                return self.fallback_outcome(
                    transaction, f"mandate not retryable: {exc}", snapshot
                )

        return AgentOutcome(
            transaction=transaction,
            decision=RecoveryDecision(
                transaction_id=transaction.id,  # from our record, never the model's
                action_taken=action,
                rationale=f"[llm] {proposal.rationale}",
                escalated_to_human=False,
                retry_schedule=schedule,
            ),
            source=DecisionSource.LLM,
            envelope=envelope,
            policy_snapshot=snapshot,
        )

    def fallback_outcome(
        self,
        transaction: FailedTransaction,
        reason: str,
        snapshot: Mapping[str, object] | None = None,
    ) -> AgentOutcome:
        """Degrade to a safe deterministic action rather than dropping the row.

        ``halt_for_manual_review`` is the default because a degraded row has had
        *no* judgement applied to it. Guessing an action -- even a mild one --
        would put an unreviewed decision into the same audit trail as reviewed
        ones. Stopping and handing the row to a person keeps the distinction
        visible and costs only latency.
        """
        escalated = self._fallback_action in {
            RecoveryAction.ESCALATE_TO_SALES,
            RecoveryAction.HALT_FOR_MANUAL_REVIEW,
        }
        return AgentOutcome(
            transaction=transaction,
            decision=RecoveryDecision(
                transaction_id=transaction.id,
                action_taken=self._fallback_action,
                rationale=(
                    f"[fallback] Discretionary tier unavailable ({reason}). "
                    f"Defaulting to {self._fallback_action.value}: no judgement was "
                    "applied to this transaction, so it stops here rather than "
                    "entering the audit trail as if it had been decided."
                ),
                escalated_to_human=escalated,
            ),
            source=DecisionSource.FALLBACK,
            error=reason,
            policy_snapshot=dict(snapshot or {}),
        )

    def decide(
        self, transaction: FailedTransaction, as_of: datetime | None = None
    ) -> RecoveryDecision:
        """Decide one transaction."""
        return self.adjudicate(transaction, as_of).decision

    def decide_many(
        self, transactions: Iterable[FailedTransaction], as_of: datetime | None = None
    ) -> list[AgentOutcome]:
        """Adjudicate a batch, preserving input order.

        A single ``as_of`` is resolved once and shared, so the batch is judged
        against one instant instead of drifting as it runs.
        """
        as_of = (as_of or datetime.now(timezone.utc)).astimezone(timezone.utc)
        return [self.adjudicate(txn, as_of) for txn in transactions]


# ===========================================================================
# Execution layer -- mocked side effects
# ===========================================================================


@dataclass(frozen=True)
class ExecutionResult:
    """What a (mocked) side effect reports back to the orchestrator."""

    transaction_id: str
    action: RecoveryAction
    status: str  # "simulated" | "failed"
    detail: str


def _mock_email_for_new_card(txn: FailedTransaction, decision: RecoveryDecision) -> str:
    """MOCK: send the card-update email that carries a tokenized update link."""
    return (
        f"queued card-update email for {txn.id}: '{txn.decline_code.value}' template, "
        f"secure update link, ${txn.amount:,.2f} balance shown"
    )


def _mock_halt_and_churn(txn: FailedTransaction, decision: RecoveryDecision) -> str:
    """MOCK: stop dunning, cancel at period end, write the receivable off."""
    return (
        f"halted dunning for {txn.id}, flagged subscription for cancellation at "
        f"period end, wrote off ${txn.amount:,.2f} (LTV ${txn.customer_ltv:,.2f} lost)"
    )


def _mock_escalate_to_sales(txn: FailedTransaction, decision: RecoveryDecision) -> str:
    """MOCK: open a priority CRM task for the account owner."""
    priority = "P1" if txn.customer_ltv >= Decimal("5000") else "P2"
    return (
        f"opened {priority} CRM task for {txn.id}: ${txn.customer_ltv:,.2f} LTV, "
        f"{txn.days_overdue} days overdue, routed to account owner"
    )


def _mock_halt_for_manual_review(txn: FailedTransaction, decision: RecoveryDecision) -> str:
    """MOCK: freeze automated recovery and queue the row for a human."""
    return (
        f"suspended automated recovery for {txn.id} and queued it for manual "
        f"review: ${txn.amount:,.2f} charge, decline "
        f"{txn.raw_decline_code or txn.decline_code.value}, "
        f"${txn.customer_ltv:,.2f} LTV"
    )


def _mock_silent_retry(txn: FailedTransaction, decision: RecoveryDecision) -> str:
    """MOCK: re-present the charge immediately, no customer contact."""
    return (
        f"submitted immediate re-presentment of ${txn.amount:,.2f} for {txn.id}; "
        "no customer notification sent"
    )


def _mock_send_discount(txn: FailedTransaction, decision: RecoveryDecision) -> str:
    """MOCK: issue a one-time discount coupon and email the offer."""
    percent = 30 if txn.customer_ltv >= Decimal("2500") else 20
    discounted = (txn.amount * Decimal(100 - percent) / Decimal(100)).quantize(Decimal("0.01"))
    return (
        f"issued {percent}% one-time coupon for {txn.id}: ${txn.amount:,.2f} -> "
        f"${discounted:,.2f}, offer email queued"
    )


def _mock_schedule_mandate_retry(txn: FailedTransaction, decision: RecoveryDecision) -> str:
    """MOCK: hand the mandate to the retry sequencer's computed window."""
    schedule = decision.retry_schedule
    assert schedule is not None  # enforced by RecoveryDecision's validator
    return (
        f"queued mandate re-presentment of ${txn.amount:,.2f} for {txn.id} at "
        f"{schedule.scheduled_for.isoformat()} "
        f"(strategy={schedule.strategy.value}, +{schedule.backoff_hours}h, "
        f"attempt #{schedule.attempt_number}, root cause "
        f"{txn.decline_root_cause.value})"
    )


#: Every action must have an executor; the completeness check below makes a
#: newly added action a startup failure rather than a silent no-op in prod.
EXECUTORS: Mapping[RecoveryAction, Callable[[FailedTransaction, RecoveryDecision], str]] = {
    RecoveryAction.EMAIL_FOR_NEW_CARD: _mock_email_for_new_card,
    RecoveryAction.HALT_AND_CHURN: _mock_halt_and_churn,
    RecoveryAction.ESCALATE_TO_SALES: _mock_escalate_to_sales,
    RecoveryAction.HALT_FOR_MANUAL_REVIEW: _mock_halt_for_manual_review,
    RecoveryAction.SILENT_RETRY: _mock_silent_retry,
    RecoveryAction.SEND_DISCOUNT: _mock_send_discount,
    RecoveryAction.SCHEDULE_MANDATE_RETRY: _mock_schedule_mandate_retry,
}

_unmapped = set(RecoveryAction) - set(EXECUTORS)
if _unmapped:  # pragma: no cover - guards developer error
    raise RuntimeError(
        "EXECUTORS is missing handlers for: "
        + ", ".join(sorted(action.value for action in _unmapped))
    )


def execute(decision: RecoveryDecision, transaction: FailedTransaction) -> ExecutionResult:
    """Run the mocked side effect for a decision.

    Real implementations would call the payment processor, the ESP, and the
    CRM here. The signature is the seam: swap the ``EXECUTORS`` mapping for
    live callables and nothing upstream changes.
    """
    if decision.transaction_id != transaction.id:
        raise ValueError(
            f"decision {decision.transaction_id} does not match transaction {transaction.id}"
        )
    executor = EXECUTORS[decision.action_taken]
    detail = executor(transaction, decision)
    logger.info("MOCK %s | %s", decision.action_taken.value, detail)
    return ExecutionResult(
        transaction_id=transaction.id,
        action=decision.action_taken,
        status="simulated",
        detail=detail,
    )


# ===========================================================================
# CLI
# ===========================================================================


def load_transactions(path: Path, limit: int | None = None) -> list[FailedTransaction]:
    """Load and validate transactions from a generated CSV."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if limit is not None:
        rows = rows[:limit]
    return [FailedTransaction(**row) for row in rows]


def _report(outcomes: Sequence[AgentOutcome], executed: Sequence[ExecutionResult]) -> str:
    total = len(outcomes)
    if total == 0:
        return "No transactions adjudicated."

    by_source = Counter(o.source.value for o in outcomes)
    by_action = Counter(o.decision.action_taken.value for o in outcomes)
    escalated = sum(1 for o in outcomes if o.decision.escalated_to_human)
    by_rule = Counter(o.rule_name for o in outcomes if o.rule_name)

    lines = [
        "",
        "Adjudication summary",
        "====================",
        f"  transactions            {total}",
        f"  decided by policy       {by_source.get('policy', 0):>4} "
        f"({by_source.get('policy', 0) / total:.0%}) -- no LLM call, no cost",
        f"  decided by LLM          {by_source.get('llm', 0):>4} "
        f"({by_source.get('llm', 0) / total:.0%})",
        f"  degraded to fallback    {by_source.get('fallback', 0):>4}",
        f"  escalated to a human    {escalated:>4}",
        "",
        "Policy rules fired",
        "------------------",
    ]
    for rule, count in by_rule.most_common():
        lines.append(f"  {rule:<32} {count:>4}")
    lines += ["", "Actions", "-------"]
    for action, count in by_action.most_common():
        lines.append(f"  {action:<24} {count:>4}  {count / total:>5.0%}")
    if executed:
        lines += ["", f"Executed (mocked): {len(executed)} side effects simulated"]
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Adjudicate failed payments: policy guardrails first, LLM second.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input", type=Path, default=Path("data") / "failed_payments.csv",
        help="CSV of failed transactions.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Adjudicate only the first N rows.")
    parser.add_argument(
        "--offline", action="store_true",
        help="Use the stub decision client instead of calling the API.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Claude model id.")
    parser.add_argument(
        "--execute", action="store_true", help="Run the mocked side effects for each decision."
    )
    parser.add_argument("--json", type=Path, default=None, help="Write decisions to this JSON file.")
    parser.add_argument("--verbose", "-v", action="store_true", help="Log each decision.")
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
    transactions = load_transactions(args.input, args.limit)

    client: DecisionClient | None
    if args.offline:
        client = StubDecisionClient()
        print("Running OFFLINE: stub decision client, no API calls.")
    elif not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        # An `ant auth login` profile also works; only warn, never block.
        print(
            "note: no ANTHROPIC_API_KEY/ANTHROPIC_AUTH_TOKEN in the environment; "
            "relying on an `ant auth login` profile. Use --offline to skip the API.",
            file=sys.stderr,
        )
        client = AnthropicDecisionClient(model=args.model)
    else:
        client = AnthropicDecisionClient(model=args.model)

    agent = RecoveryAgent(decision_client=client)
    outcomes = agent.decide_many(transactions)

    executed: list[ExecutionResult] = []
    if args.execute:
        executed = [execute(o.decision, o.transaction) for o in outcomes]

    for outcome in outcomes:
        decision = outcome.decision
        flag = " [HUMAN]" if decision.escalated_to_human else ""
        print(
            f"{decision.transaction_id}  {outcome.transaction.decline_code.value:<24}"
            f"{decision.action_taken.value:<20} ({outcome.source.value}){flag}"
        )
        if args.verbose:
            print(f"    {decision.rationale}")

    print(_report(outcomes, executed))

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                **o.decision.model_dump(mode="json"),
                "source": o.source.value,
                "rule_name": o.rule_name,
            }
            for o in outcomes
        ]
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote {len(payload)} decisions -> {args.json.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
