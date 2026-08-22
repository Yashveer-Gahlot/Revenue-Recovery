"""Tests for the policy guardrails, the LLM tier boundary, and execution.

The central claim under test is that the policy engine is *authoritative*:
no hard decline, no fatigued contact, and no aged high-value receivable ever
reaches the model, regardless of what the model would have said.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import (  # noqa: E402
    EXECUTORS,
    AnthropicDecisionClient,
    MandateRetrySequencer,
    ProposalEnvelope,
    DecisionSource,
    LLMDecisionError,
    PolicyEngine,
    PolicyThresholds,
    RecoveryAgent,
    StubDecisionClient,
    execute,
)
from models import (  # noqa: E402
    HARD_DECLINE_CODES,
    LLMConfidence,
    SOFT_DECLINE_CODES,
    DeclineCode,
    FailedTransaction,
    LLMAction,
    LLMRecoveryProposal,
    RecoveryAction,
    RecoveryDecision,
)


#: Fixed reference instant, so every date-sensitive assertion is deterministic.
_AS_OF = datetime(2026, 8, 22, 12, 0, tzinfo=timezone.utc)


def txn(
    decline_code: DeclineCode = DeclineCode.INSUFFICIENT_FUNDS,
    days_overdue: int = 1,
    contact_attempts: int = 0,
    customer_ltv: str = "100.00",
    amount: str = "49.00",
    id: str = "txn_test000001",
) -> FailedTransaction:
    """A transaction that clears every guardrail unless a field is overridden."""
    return FailedTransaction(
        id=id,
        amount=Decimal(amount),
        decline_code=decline_code,
        days_overdue=days_overdue,
        contact_attempts=contact_attempts,
        customer_ltv=Decimal(customer_ltv),
    )


class SpyClient:
    """Decision client that records every call it receives."""

    def __init__(self, action: LLMAction = LLMAction.SILENT_RETRY) -> None:
        self.calls: list[FailedTransaction] = []
        self._action = action

    def propose(self, transaction: FailedTransaction) -> ProposalEnvelope:
        self.calls.append(transaction)
        proposal = LLMRecoveryProposal(
            action=self._action,
            rationale="spy client canned rationale for tests",
            confidence=LLMConfidence.HIGH,
        )
        return ProposalEnvelope(
            proposal=proposal,
            raw_json=proposal.model_dump_json(),
            model="spy://test",
            latency_ms=0.0,
        )


class ExplodingClient:
    """Decision client that always fails, to exercise the degraded path."""

    def propose(self, transaction: FailedTransaction) -> ProposalEnvelope:
        raise LLMDecisionError("simulated outage")


# ---------------------------------------------------------------------------
# Rule 1 -- hard declines bypass the LLM
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("code", HARD_DECLINE_CODES, ids=lambda c: c.value)
def test_every_hard_decline_returns_email_for_new_card(code: DeclineCode) -> None:
    spy = SpyClient()
    outcome = RecoveryAgent(decision_client=spy).adjudicate(txn(decline_code=code))

    assert outcome.decision.action_taken is RecoveryAction.EMAIL_FOR_NEW_CARD
    assert outcome.source is DecisionSource.POLICY
    assert outcome.rule_name == "hard_decline_terminal"
    assert spy.calls == [], "hard decline must never reach the LLM"


def test_hard_decline_bypasses_llm_even_when_it_would_clear_other_rules() -> None:
    spy = SpyClient()
    outcome = RecoveryAgent(decision_client=spy).adjudicate(
        txn(decline_code=DeclineCode.STOLEN_CARD, days_overdue=0, contact_attempts=0)
    )
    assert outcome.decision.action_taken is RecoveryAction.EMAIL_FOR_NEW_CARD
    assert spy.calls == []


# ---------------------------------------------------------------------------
# Rule 2 -- contact fatigue
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("attempts", [3, 4, 7, 20])
def test_contact_attempts_at_or_above_three_halts(attempts: int) -> None:
    spy = SpyClient()
    outcome = RecoveryAgent(decision_client=spy).adjudicate(txn(contact_attempts=attempts))

    assert outcome.decision.action_taken is RecoveryAction.HALT_AND_CHURN
    assert outcome.rule_name == "contact_fatigue_exhausted"
    assert spy.calls == []


@pytest.mark.parametrize("attempts", [0, 1, 2])
def test_contact_attempts_below_three_reach_the_llm(attempts: int) -> None:
    spy = SpyClient()
    outcome = RecoveryAgent(decision_client=spy).adjudicate(txn(contact_attempts=attempts))

    assert outcome.source is DecisionSource.LLM
    assert len(spy.calls) == 1


# ---------------------------------------------------------------------------
# Rule 3 -- aged, high-value receivables go to a human
# ---------------------------------------------------------------------------


def test_aged_high_value_escalates_to_sales() -> None:
    spy = SpyClient()
    outcome = RecoveryAgent(decision_client=spy).adjudicate(
        txn(days_overdue=15, customer_ltv="500.01")
    )

    assert outcome.decision.action_taken is RecoveryAction.ESCALATE_TO_SALES
    assert outcome.decision.escalated_to_human is True
    assert outcome.rule_name == "high_value_aged_receivable"
    assert spy.calls == []


@pytest.mark.parametrize(
    "days_overdue, ltv, reason",
    [
        (14, "5000.00", "days_overdue is not strictly greater than 14"),
        (15, "500.00", "ltv is not strictly greater than 500"),
        (14, "500.00", "neither threshold is exceeded"),
        (60, "499.99", "high age but low value"),
    ],
)
def test_escalation_boundaries_are_strict(days_overdue: int, ltv: str, reason: str) -> None:
    spy = SpyClient()
    outcome = RecoveryAgent(decision_client=spy).adjudicate(
        txn(days_overdue=days_overdue, customer_ltv=ltv)
    )
    assert outcome.source is DecisionSource.LLM, reason
    assert outcome.decision.action_taken is not RecoveryAction.ESCALATE_TO_SALES


# ---------------------------------------------------------------------------
# Rule precedence
# ---------------------------------------------------------------------------


def test_hard_decline_wins_over_contact_fatigue() -> None:
    outcome = RecoveryAgent(decision_client=SpyClient()).adjudicate(
        txn(decline_code=DeclineCode.EXPIRED_CARD, contact_attempts=9)
    )
    assert outcome.decision.action_taken is RecoveryAction.EMAIL_FOR_NEW_CARD


def test_contact_fatigue_wins_over_escalation_by_default() -> None:
    """Documents the default trade-off: fatigue is checked before value."""
    outcome = RecoveryAgent(decision_client=SpyClient()).adjudicate(
        txn(contact_attempts=3, days_overdue=90, customer_ltv="50000.00")
    )
    assert outcome.decision.action_taken is RecoveryAction.HALT_AND_CHURN


def test_rule_order_is_swappable() -> None:
    """A revenue team preferring value over fatigue reorders the rule tuple."""
    from agent import _rule_contact_fatigue, _rule_hard_decline, _rule_high_value_aged

    value_first = PolicyEngine(
        rules=(_rule_hard_decline(), _rule_high_value_aged(), _rule_contact_fatigue())
    )
    outcome = RecoveryAgent(policy=value_first, decision_client=SpyClient()).adjudicate(
        txn(contact_attempts=3, days_overdue=90, customer_ltv="50000.00")
    )
    assert outcome.decision.action_taken is RecoveryAction.ESCALATE_TO_SALES


def test_thresholds_are_configurable() -> None:
    strict = PolicyEngine(thresholds=PolicyThresholds(max_contact_attempts=1))
    outcome = RecoveryAgent(policy=strict, decision_client=SpyClient()).adjudicate(
        txn(contact_attempts=1)
    )
    assert outcome.decision.action_taken is RecoveryAction.HALT_AND_CHURN


# ---------------------------------------------------------------------------
# LLM tier
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("code", SOFT_DECLINE_CODES, ids=lambda c: c.value)
def test_clean_soft_declines_reach_the_llm(code: DeclineCode) -> None:
    spy = SpyClient()
    outcome = RecoveryAgent(decision_client=spy).adjudicate(txn(decline_code=code))
    assert outcome.source is DecisionSource.LLM
    assert len(spy.calls) == 1


@pytest.mark.parametrize("action", list(LLMAction), ids=lambda a: a.value)
def test_llm_actions_are_passed_through(action: LLMAction) -> None:
    outcome = RecoveryAgent(decision_client=SpyClient(action)).adjudicate(txn())
    assert outcome.decision.action_taken.value == action.value
    assert outcome.decision.escalated_to_human is False


def test_transaction_id_comes_from_the_record_not_the_model() -> None:
    """The model never supplies an id, so it cannot misroute a real action."""
    assert "transaction_id" not in LLMRecoveryProposal.model_fields
    outcome = RecoveryAgent(decision_client=SpyClient()).adjudicate(txn(id="txn_realid0001"))
    assert outcome.decision.transaction_id == "txn_realid0001"


@pytest.mark.parametrize("forbidden", ["halt_and_churn", "escalate_to_sales", "email_for_new_card"])
def test_schema_makes_policy_owned_actions_unrepresentable(forbidden: str) -> None:
    with pytest.raises(ValidationError):
        LLMRecoveryProposal(
            action=forbidden,
            rationale="should never validate",
            confidence=LLMConfidence.HIGH,
        )


def test_llm_outage_degrades_to_manual_review() -> None:
    """A row with no judgement applied stops for a human, it is not guessed at."""
    outcome = RecoveryAgent(decision_client=ExplodingClient()).adjudicate(txn())
    assert outcome.source is DecisionSource.FALLBACK
    assert outcome.decision.action_taken is RecoveryAction.HALT_FOR_MANUAL_REVIEW
    assert "simulated outage" in outcome.decision.rationale
    assert outcome.decision.escalated_to_human is True


def test_policy_only_queue_never_builds_an_api_client(monkeypatch) -> None:
    """No credentials needed when every row is resolved by the guardrails."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    def explode(*_args, **_kwargs):
        raise AssertionError("AnthropicDecisionClient must not be constructed")

    monkeypatch.setattr(AnthropicDecisionClient, "__init__", explode)
    agent = RecoveryAgent()  # no client injected
    outcomes = agent.decide_many(
        [txn(decline_code=DeclineCode.STOLEN_CARD), txn(contact_attempts=5)]
    )
    assert {o.source for o in outcomes} == {DecisionSource.POLICY}


def test_hard_decline_guard_catches_a_misconfigured_rule_set() -> None:
    """A custom rule set that drops rule 1 must still not retry a dead card."""
    from agent import _rule_contact_fatigue

    agent = RecoveryAgent(
        policy=PolicyEngine(rules=(_rule_contact_fatigue(),)),
        decision_client=SpyClient(),
    )
    outcome = agent.adjudicate(txn(decline_code=DeclineCode.STOLEN_CARD))
    assert outcome.decision.action_taken is RecoveryAction.EMAIL_FOR_NEW_CARD
    assert outcome.rule_name == "hard_decline_guard"


# ---------------------------------------------------------------------------
# Execution layer
# ---------------------------------------------------------------------------


def test_every_action_has_an_executor() -> None:
    assert set(EXECUTORS) == set(RecoveryAction)


@pytest.mark.parametrize("action", list(RecoveryAction), ids=lambda a: a.value)
def test_execute_simulates_each_action(action: RecoveryAction) -> None:
    transaction = txn()
    schedule = None
    if action is RecoveryAction.SCHEDULE_MANDATE_RETRY:
        # A scheduled retry is invalid without a window, so build a real one.
        schedule = MandateRetrySequencer().sequence(transaction, _AS_OF)
    decision = RecoveryDecision(
        transaction_id=transaction.id,
        action_taken=action,
        rationale="exercising the mocked executor for this action",
        escalated_to_human=action
        in {RecoveryAction.ESCALATE_TO_SALES, RecoveryAction.HALT_FOR_MANUAL_REVIEW},
        retry_schedule=schedule,
    )
    result = execute(decision, transaction)
    assert result.status == "simulated"
    assert result.action is action
    assert transaction.id in result.detail


def test_execute_rejects_mismatched_transaction() -> None:
    decision = RecoveryDecision(
        transaction_id="txn_someoneelse",
        action_taken=RecoveryAction.SILENT_RETRY,
        rationale="a decision belonging to a different transaction",
    )
    with pytest.raises(ValueError, match="does not match"):
        execute(decision, txn())


# ---------------------------------------------------------------------------
# Stub client (offline path)
# ---------------------------------------------------------------------------


def test_stub_client_returns_a_raw_json_envelope() -> None:
    """The offline tier must produce the same artefacts the audit log needs."""
    envelope = StubDecisionClient().propose(txn())
    assert envelope.raw_json is not None
    parsed = json.loads(envelope.raw_json)
    assert set(parsed) == {"action", "rationale", "confidence"}
    assert envelope.model == "stub://deterministic"


def test_stub_client_only_emits_eligible_actions() -> None:
    stub = StubDecisionClient()
    cases = [
        txn(days_overdue=0),
        txn(days_overdue=10, contact_attempts=2, customer_ltv="9000.00"),
        txn(days_overdue=8, contact_attempts=1),
    ]
    actions = {stub.propose(t).proposal.action for t in cases}
    assert actions <= set(LLMAction)
    assert len(actions) == 3, "stub should exercise all three branches"
