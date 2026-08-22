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
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional, Protocol, Sequence

from models import (
    LLM_ELIGIBLE_ACTIONS,
    DeclineType,
    FailedTransaction,
    LLMAction,
    LLMConfidence,
    LLMRecoveryProposal,
    RecoveryAction,
    RecoveryDecision,
)

logger = logging.getLogger("revenue_recovery.agent")

DEFAULT_MODEL = "claude-opus-5"
DEFAULT_MAX_TOKENS = 4096
DEFAULT_EFFORT = "low"  # per-transaction triage; not a reasoning-heavy task

__all__ = [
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
    ) -> None:
        self.thresholds = thresholds or PolicyThresholds()
        self.rules: tuple[PolicyRule, ...] = tuple(
            rules
            if rules is not None
            else (
                _rule_unknown_decline(),
                _rule_hard_decline(),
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
        }

    def evaluate(self, transaction: FailedTransaction) -> PolicyVerdict:
        """Return the first firing rule's decision, or an unhandled verdict."""
        for rule in self.rules:
            if rule.matches(transaction, self.thresholds):
                decision = RecoveryDecision(
                    transaction_id=transaction.id,
                    action_taken=rule.action,
                    rationale=f"[policy:{rule.name}] "
                    + rule.explain(transaction, self.thresholds),
                    escalated_to_human=rule.escalated_to_human,
                )
                logger.debug("policy rule %s fired for %s", rule.name, transaction.id)
                return PolicyVerdict(decision=decision, rule_name=rule.name)
        return PolicyVerdict(decision=None, rule_name=None)


# ===========================================================================
# LLM tier -- structured output over a deliberately narrow schema
# ===========================================================================

SYSTEM_PROMPT = """\
You are the discretionary tier of a subscription revenue-recovery system.

A deterministic policy engine has already run and has NOT resolved this case. \
That means the following are guaranteed true and must not be re-litigated:
- The decline is SOFT (transient). The card is valid and a retry can succeed.
- The customer has been contacted fewer than 3 times.
- The account is not simultaneously aged (>14 days overdue) and high-value (>$500 LTV).

Choose exactly one action:

- silent_retry: re-present the card now with no customer contact. Best for very \
recent failures and transient gateway/issuer errors, where the friction of \
contacting the customer buys nothing.
- delay_retry: wait for a better attempt window (a payday boundary, or a cooling \
period after an issuer-side limit) and then re-present. Best for balance and \
velocity problems where an immediate retry just earns a second decline and \
another interchange fee.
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
            action=LLMAction.DELAY_RETRY,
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

    def adjudicate(self, transaction: FailedTransaction) -> AgentOutcome:
        """Decide one transaction and report which tier decided it."""
        snapshot = self.policy.snapshot()
        verdict = self.policy.evaluate(transaction)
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

        return AgentOutcome(
            transaction=transaction,
            decision=RecoveryDecision(
                transaction_id=transaction.id,  # from our record, never the model's
                action_taken=action,
                rationale=f"[llm] {proposal.rationale}",
                escalated_to_human=False,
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

    def decide(self, transaction: FailedTransaction) -> RecoveryDecision:
        """Decide one transaction."""
        return self.adjudicate(transaction).decision

    def decide_many(self, transactions: Iterable[FailedTransaction]) -> list[AgentOutcome]:
        """Adjudicate a batch, preserving input order."""
        return [self.adjudicate(txn) for txn in transactions]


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


def _mock_delay_retry(txn: FailedTransaction, decision: RecoveryDecision) -> str:
    """MOCK: schedule the retry for the next favourable attempt window."""
    delay_days = 3 if txn.days_overdue < 7 else 5
    return (
        f"scheduled retry of ${txn.amount:,.2f} for {txn.id} in {delay_days} days "
        "(next payday window)"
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
    RecoveryAction.DELAY_RETRY: _mock_delay_retry,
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
