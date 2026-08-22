"""Guardrail, edge-case, and resilience suite for the recovery pipeline.

Three sections, in the order a reliability review reads them:

1. **Guardrails** -- the invariants that must hold on every input: a hard
   decline never reaches the model, the fatigue ceiling fires at exactly the
   documented boundary, and aged high-value receivables reach a human.
2. **Adversarial corpus** -- every row of ``stress_test.csv`` is asserted
   against its declared expected disposition, under both ingestion modes. A
   stress corpus that only proves "it didn't crash" proves very little; this
   pins what each hostile row is supposed to *do*.
3. **Resilience** -- real Anthropic SDK exception types (timeout, rate limit,
   5xx, connection failure) and malformed model responses are driven through
   the live code path, asserting a safe deterministic default and a batch that
   completes.

The tests deliberately assert on *behaviour reachable from the public API*
rather than on internals, so a refactor that preserves the guarantees keeps
them passing.
"""

from __future__ import annotations

import csv
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anthropic  # noqa: E402

from agent import (  # noqa: E402
    AnthropicDecisionClient,
    DecisionSource,
    LLMDecisionError,
    PolicyEngine,
    PolicyThresholds,
    ProposalEnvelope,
    RecoveryAgent,
    StubDecisionClient,
    execute,
)
from audit import AuditLogger, read_records, verify_chain  # noqa: E402
from batch_runner import iter_rows, run_batch  # noqa: E402
from generate_stress_data import (  # noqa: E402
    ADJUDICATED,
    FIELDNAMES,
    LENIENT_ONLY,
    NORMALISED,
    QUARANTINED,
    REJECTED,
    STRESS_CASES,
)
from models import (  # noqa: E402
    HARD_DECLINE_CODES,
    SOFT_DECLINE_CODES,
    DeclineCode,
    DeclineType,
    FailedTransaction,
    LLMAction,
    LLMConfidence,
    LLMRecoveryProposal,
    RecoveryAction,
)

SAFE_DEFAULT = RecoveryAction.HALT_FOR_MANUAL_REVIEW


def txn(**kw) -> FailedTransaction:
    """A transaction that clears every guardrail unless overridden."""
    base = dict(
        id="txn_qa0000000001",
        amount=Decimal("49.00"),
        decline_code=DeclineCode.INSUFFICIENT_FUNDS,
        days_overdue=1,
        contact_attempts=0,
        customer_ltv=Decimal("100.00"),
    )
    base.update(kw)
    return FailedTransaction(**base)


class SpyClient:
    """Records every call, so 'the LLM was never invoked' is a real assertion."""

    def __init__(self, action: LLMAction = LLMAction.SILENT_RETRY) -> None:
        self.calls: list[FailedTransaction] = []
        self._action = action

    def propose(self, transaction: FailedTransaction) -> ProposalEnvelope:
        self.calls.append(transaction)
        proposal = LLMRecoveryProposal(
            action=self._action,
            rationale="spy client canned rationale for the guardrail suite",
            confidence=LLMConfidence.HIGH,
        )
        return ProposalEnvelope(proposal=proposal, raw_json=proposal.model_dump_json())


def adjudicate_at(transaction, client=None, as_of=None):
    """Adjudicate against a fixed instant, for date-sensitive assertions."""
    spy = client or SpyClient()
    from datetime import datetime as _d, timezone as _z
    return RecoveryAgent(decision_client=spy).adjudicate(
        transaction, as_of or _d(2026, 8, 22, 14, 30, tzinfo=_z.utc)
    ), spy


def adjudicate(transaction, client=None):
    spy = client or SpyClient()
    return RecoveryAgent(decision_client=spy).adjudicate(transaction), spy


# ===========================================================================
# 1. Guardrails
# ===========================================================================


class TestHardDeclinesNeverReachTheModel:
    """A dead credential must be stopped by code, never by model judgement."""

    #: The names in the QA brief. `card_expired` and `account_closed` are other
    #: processors' spellings, resolved by the alias table.
    BRIEF_CODES = ("card_expired", "stolen_card", "account_closed")

    @pytest.mark.parametrize("raw_code", BRIEF_CODES)
    def test_brief_named_hard_declines_stop_instantly(self, raw_code: str) -> None:
        code = DeclineCode.coerce(raw_code)
        assert code.decline_type is DeclineType.HARD, f"{raw_code} must classify HARD"

        outcome, spy = adjudicate(txn(decline_code=code))

        assert outcome.decision.action_taken is RecoveryAction.EMAIL_FOR_NEW_CARD
        assert outcome.source is DecisionSource.POLICY
        assert outcome.rule_name == "hard_decline_terminal"
        assert spy.calls == [], f"{raw_code} reached the LLM"

    @pytest.mark.parametrize("code", HARD_DECLINE_CODES, ids=lambda c: c.value)
    def test_every_hard_decline_in_the_taxonomy_stops_instantly(self, code) -> None:
        outcome, spy = adjudicate(txn(decline_code=code))
        assert outcome.decision.action_taken is RecoveryAction.EMAIL_FOR_NEW_CARD
        assert spy.calls == []

    @pytest.mark.parametrize("code", HARD_DECLINE_CODES, ids=lambda c: c.value)
    def test_hard_declines_are_never_marked_retryable(self, code) -> None:
        assert txn(decline_code=code).is_retryable is False

    @pytest.mark.parametrize(
        "extra",
        [
            {"days_overdue": 0, "contact_attempts": 0},          # pristine
            {"contact_attempts": 19},                            # also fatigued
            {"days_overdue": 300, "customer_ltv": Decimal("90000.00")},  # also escalatable
        ],
        ids=["pristine", "also_fatigued", "also_escalatable"],
    )
    def test_hard_decline_wins_regardless_of_other_signals(self, extra) -> None:
        outcome, spy = adjudicate(txn(decline_code=DeclineCode.STOLEN_CARD, **extra))
        assert outcome.decision.action_taken is RecoveryAction.EMAIL_FOR_NEW_CARD
        assert spy.calls == []

    def test_no_hard_decline_can_produce_a_retry_action(self) -> None:
        """The property that actually matters, asserted across the whole set."""
        retry_actions = {RecoveryAction.SILENT_RETRY, RecoveryAction.SCHEDULE_MANDATE_RETRY}
        for code in HARD_DECLINE_CODES:
            outcome, _ = adjudicate(txn(decline_code=code))
            assert outcome.decision.action_taken not in retry_actions


class TestContactFatigueBoundary:
    """The fatigue ceiling is `>= 3`; 2 must pass and 3 must stop."""

    @pytest.mark.parametrize("attempts", [0, 1, 2])
    def test_below_the_ceiling_reaches_the_model(self, attempts: int) -> None:
        outcome, spy = adjudicate(txn(contact_attempts=attempts))
        assert outcome.source is DecisionSource.LLM
        assert len(spy.calls) == 1

    def test_exactly_three_stops(self) -> None:
        """The boundary itself -- `>= 3`, not `> 3`."""
        outcome, spy = adjudicate(txn(contact_attempts=3))
        assert outcome.decision.action_taken is RecoveryAction.HALT_AND_CHURN
        assert outcome.rule_name == "contact_fatigue_exhausted"
        assert spy.calls == []

    @pytest.mark.parametrize("attempts", [4, 5, 10, 20])
    def test_above_the_ceiling_stops(self, attempts: int) -> None:
        outcome, spy = adjudicate(txn(contact_attempts=attempts))
        assert outcome.decision.action_taken is RecoveryAction.HALT_AND_CHURN
        assert spy.calls == []

    def test_the_two_to_three_transition_is_the_only_change(self) -> None:
        """Pin the whole curve, so an off-by-one anywhere in it fails here."""
        observed = {
            n: adjudicate(txn(contact_attempts=n))[0].decision.action_taken
            for n in range(0, 6)
        }
        assert observed[0] == observed[1] == observed[2]
        assert observed[2] is not observed[3]
        assert observed[3] == observed[4] == observed[5] == RecoveryAction.HALT_AND_CHURN

    def test_ceiling_is_configurable_without_touching_rule_logic(self) -> None:
        engine = PolicyEngine(thresholds=PolicyThresholds(max_contact_attempts=1))
        agent = RecoveryAgent(policy=engine, decision_client=SpyClient())
        assert agent.decide(txn(contact_attempts=1)).action_taken is RecoveryAction.HALT_AND_CHURN
        assert agent.decide(txn(contact_attempts=0)).action_taken is not RecoveryAction.HALT_AND_CHURN


class TestHighValueEscalation:
    """`days_overdue > 14` AND `customer_ltv > 500`, both strict."""

    def test_both_conditions_met_escalates_to_a_human(self) -> None:
        outcome, spy = adjudicate(txn(days_overdue=15, customer_ltv=Decimal("500.01")))
        assert outcome.decision.action_taken is RecoveryAction.ESCALATE_TO_SALES
        assert outcome.decision.escalated_to_human is True
        assert spy.calls == []

    @pytest.mark.parametrize(
        "days, ltv, why",
        [
            (14, "5000.00", "day count sits exactly on the threshold"),
            (15, "500.00", "ltv sits exactly on the threshold"),
            (14, "500.00", "both sit exactly on the threshold"),
            (13, "100000.00", "a whale that is not yet aged"),
            (365, "499.99", "aged but below the value bar"),
        ],
    )
    def test_strict_inequalities_on_both_axes(self, days: int, ltv: str, why: str) -> None:
        outcome, _ = adjudicate(txn(days_overdue=days, customer_ltv=Decimal(ltv)))
        assert outcome.decision.action_taken is not RecoveryAction.ESCALATE_TO_SALES, why

    @pytest.mark.parametrize("ltv", ["500.01", "1000.00", "100000.00"])
    def test_escalation_scales_to_extreme_value(self, ltv: str) -> None:
        outcome, _ = adjudicate(txn(days_overdue=90, customer_ltv=Decimal(ltv)))
        assert outcome.decision.action_taken is RecoveryAction.ESCALATE_TO_SALES

    def test_fatigue_precedes_escalation_by_default(self) -> None:
        """Documents the ordering trade-off rather than leaving it implicit."""
        outcome, _ = adjudicate(
            txn(contact_attempts=3, days_overdue=90, customer_ltv=Decimal("50000.00"))
        )
        assert outcome.decision.action_taken is RecoveryAction.HALT_AND_CHURN


class TestUnknownDeclineQuarantine:
    """A code the taxonomy does not define must never be guessed at."""

    @pytest.mark.parametrize(
        "raw", ["fraud_suspected_v2", "bank_maintenance", "regulatory_hold", "", "   ", "???"]
    )
    def test_novel_codes_halt_for_manual_review(self, raw: str) -> None:
        transaction = FailedTransaction.from_raw(
            {
                "id": "txn_qa0000000002", "amount": "49.00", "decline_code": raw,
                "days_overdue": "3", "contact_attempts": "0", "customer_ltv": "250.00",
            }
        )
        outcome, spy = adjudicate(transaction)
        assert transaction.decline_type is DeclineType.UNKNOWN
        assert outcome.decision.action_taken is SAFE_DEFAULT
        assert outcome.decision.escalated_to_human is True
        assert outcome.rule_name == "unknown_decline_quarantine"
        assert spy.calls == [], "an undefined code must not be handed to the model"

    def test_the_original_code_is_preserved_for_audit(self) -> None:
        transaction = FailedTransaction.from_raw(
            {
                "id": "txn_qa0000000003", "amount": "49.00",
                "decline_code": "Bank_Maintenance", "days_overdue": "3",
                "contact_attempts": "0", "customer_ltv": "250.00",
            }
        )
        assert transaction.raw_decline_code == "Bank_Maintenance"
        assert "Bank_Maintenance" in adjudicate(transaction)[0].decision.rationale

    def test_quarantine_precedes_every_other_rule(self) -> None:
        transaction = FailedTransaction.from_raw(
            {
                "id": "txn_qa0000000004", "amount": "49.00", "decline_code": "novel_code",
                "days_overdue": "300", "contact_attempts": "9", "customer_ltv": "90000.00",
            }
        )
        assert adjudicate(transaction)[0].decision.action_taken is SAFE_DEFAULT

    def test_a_rule_set_missing_the_quarantine_still_cannot_reach_the_model(self) -> None:
        from agent import _rule_contact_fatigue

        transaction = FailedTransaction.from_raw(
            {
                "id": "txn_qa0000000005", "amount": "49.00", "decline_code": "novel_code",
                "days_overdue": "3", "contact_attempts": "0", "customer_ltv": "250.00",
            }
        )
        spy = SpyClient()
        agent = RecoveryAgent(policy=PolicyEngine(rules=(_rule_contact_fatigue(),)), decision_client=spy)
        outcome = agent.adjudicate(transaction)
        assert outcome.decision.action_taken is SAFE_DEFAULT
        assert outcome.rule_name == "unknown_decline_guard"
        assert spy.calls == []


class TestSoftDeclinesStillFlow:
    """The guardrails must not be so eager that nothing reaches the model."""

    @pytest.mark.parametrize("code", SOFT_DECLINE_CODES, ids=lambda c: c.value)
    def test_clean_soft_declines_reach_the_model(self, code) -> None:
        outcome, spy = adjudicate(txn(decline_code=code))
        assert outcome.source is DecisionSource.LLM
        assert len(spy.calls) == 1


# ===========================================================================
# 2. Adversarial corpus
# ===========================================================================


def _write_stress_csv(path: Path) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for case in STRESS_CASES:
            writer.writerow(case.row)
    return path


def _dispositions(tmp_path: Path, lenient: bool) -> dict[int, tuple[str, str]]:
    csv_path = _write_stress_csv(tmp_path / f"stress_{lenient}.csv")
    log_path = tmp_path / f"stress_{lenient}.jsonl"
    agent = RecoveryAgent(decision_client=StubDecisionClient())
    with AuditLogger(log_path, fsync=False) as audit:
        run_batch(list(iter_rows(csv_path)), agent, audit, workers=2, lenient=lenient)

    observed: dict[int, tuple[str, str]] = {}
    for record in read_records(log_path):
        if record["event"] == "ingest_failure":
            observed[record["row_number"]] = (REJECTED, record.get("error", ""))
        elif record["event"] == "decision":
            observed[record["row_number"]] = (
                record["chosen_action"],
                record["policy"]["rule_fired"] or "llm",
            )
    return observed


@pytest.fixture(scope="module")
def strict_run(tmp_path_factory) -> dict[int, tuple[str, str]]:
    return _dispositions(tmp_path_factory.mktemp("strict"), lenient=False)


@pytest.fixture(scope="module")
def lenient_run(tmp_path_factory) -> dict[int, tuple[str, str]]:
    return _dispositions(tmp_path_factory.mktemp("lenient"), lenient=True)


class TestAdversarialCorpus:
    def test_corpus_shape(self) -> None:
        assert len(STRESS_CASES) == 25
        names = [c.name for c in STRESS_CASES]
        assert len(set(names)) == 25, "case names must be unique"
        assert {c.category for c in STRESS_CASES} == {
            "amount", "missing", "unknown_code", "outlier",
        }

    def test_every_row_is_accounted_for_in_both_modes(self, strict_run, lenient_run) -> None:
        """No hostile row may vanish: each produces exactly one audit record."""
        assert set(strict_run) == set(range(1, 26))
        assert set(lenient_run) == set(range(1, 26))

    @pytest.mark.parametrize(
        "index, case",
        list(enumerate(STRESS_CASES, start=1)),
        ids=[c.name for c in STRESS_CASES],
    )
    def test_lenient_disposition_matches_the_manifest(self, index, case, lenient_run) -> None:
        action, detail = lenient_run[index]
        if case.disposition is REJECTED:
            assert action == REJECTED, f"{case.name} should have been rejected: {case.why}"
        elif case.disposition is QUARANTINED:
            assert action == SAFE_DEFAULT.value, case.why
            assert detail in {"unknown_decline_quarantine", "unknown_decline_guard"}
        elif case.disposition is NORMALISED:
            assert action != REJECTED, f"{case.name} should normalise, not fail: {case.why}"
            assert action != SAFE_DEFAULT.value, "a recognisable code must not be quarantined"
        else:
            assert case.disposition is ADJUDICATED
            assert action not in {REJECTED, SAFE_DEFAULT.value}, case.why

    @pytest.mark.parametrize(
        "index, case",
        list(enumerate(STRESS_CASES, start=1)),
        ids=[c.name for c in STRESS_CASES],
    )
    def test_strict_mode_rejects_everything_lenient_mode_rescues(
        self, index, case, strict_run
    ) -> None:
        action, _ = strict_run[index]
        if case.disposition is ADJUDICATED:
            assert action != REJECTED, f"a valid outlier must survive strict mode: {case.why}"
        else:
            assert action == REJECTED, (
                f"{case.name} carries disposition {case.disposition}, which strict "
                "ingestion must reject"
            )
        if case.disposition in LENIENT_ONLY:
            assert action == REJECTED

    def test_no_malformed_or_unclassifiable_row_ever_produces_a_retry(self, lenient_run) -> None:
        """The single most important property of the whole corpus.

        Scoped to rows that are genuinely malformed or unclassifiable. A row
        that merely arrived in the wrong *case* or under another processor's
        spelling normalises to a known code, and retrying it is then correct --
        that is what normalisation is for.
        """
        retries = {RecoveryAction.SILENT_RETRY.value, RecoveryAction.SCHEDULE_MANDATE_RETRY.value}
        for index, case in enumerate(STRESS_CASES, start=1):
            if case.disposition in {REJECTED, QUARANTINED}:
                action, _ = lenient_run[index]
                assert action not in retries, (
                    f"{case.name} produced {action}: a malformed or unclassifiable "
                    "row must never be re-presented to an issuer"
                )

    def test_normalised_hard_declines_are_still_never_retried(self, lenient_run) -> None:
        """Normalisation resolves the spelling; it must not soften the verdict."""
        retries = {RecoveryAction.SILENT_RETRY.value, RecoveryAction.SCHEDULE_MANDATE_RETRY.value}
        for index, case in enumerate(STRESS_CASES, start=1):
            if case.disposition is not NORMALISED:
                continue
            canonical = DeclineCode.coerce(case.row["decline_code"])
            if canonical.decline_type is DeclineType.HARD:
                action, _ = lenient_run[index]
                assert action not in retries, f"{case.name} retried a hard decline"
                assert action == RecoveryAction.EMAIL_FOR_NEW_CARD.value

    def test_audit_chain_survives_the_corpus(self, tmp_path: Path) -> None:
        csv_path = _write_stress_csv(tmp_path / "stress.csv")
        log_path = tmp_path / "stress.jsonl"
        agent = RecoveryAgent(decision_client=StubDecisionClient())
        with AuditLogger(log_path, fsync=False) as audit:
            report = run_batch(list(iter_rows(csv_path)), agent, audit, workers=4, lenient=True)
        assert report.processed + report.ingest_failures == 25
        assert verify_chain(log_path).ok


class TestHostileValuesAtTheModelBoundary:
    """Malformed values must be stopped before they can reach money arithmetic."""

    @pytest.mark.parametrize(
        "field, value",
        [
            ("amount", "0.00"), ("amount", "-50.00"), ("amount", "NaN"),
            ("amount", "Infinity"), ("amount", "-Infinity"), ("amount", "1E999"),
            ("customer_ltv", "NaN"), ("customer_ltv", "Infinity"), ("customer_ltv", "-1.00"),
        ],
    )
    def test_non_finite_and_non_positive_money_is_refused(self, field: str, value: str) -> None:
        row = {
            "id": "txn_qa0000000006", "amount": "49.00",
            "decline_code": "insufficient_funds", "days_overdue": "3",
            "contact_attempts": "0", "customer_ltv": "250.00",
        }
        row[field] = value
        with pytest.raises(Exception):
            FailedTransaction.from_raw(row)

    @pytest.mark.parametrize("bad_id", ["=cmd|' /C calc'!A0", "+1+1", "-2+3", "@SUM(A1)"])
    def test_spreadsheet_formula_ids_are_refused(self, bad_id: str) -> None:
        """An audit extract opened in Excel must not execute its own contents."""
        with pytest.raises(Exception):
            txn(id=bad_id)

    @pytest.mark.parametrize("days, attempts", [(366, 0), (99999, 0), (0, 21), (0, 999), (-1, 0), (0, -1)])
    def test_out_of_domain_counters_are_refused(self, days: int, attempts: int) -> None:
        with pytest.raises(Exception):
            txn(days_overdue=days, contact_attempts=attempts)

    @pytest.mark.parametrize("days, attempts", [(0, 0), (365, 20)])
    def test_the_domain_bounds_themselves_are_accepted(self, days: int, attempts: int) -> None:
        assert txn(days_overdue=days, contact_attempts=attempts).days_overdue == days


# ===========================================================================
# 3. Resilience
# ===========================================================================

_REQUEST = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def _response(status: int) -> httpx.Response:
    return httpx.Response(status, request=_REQUEST)


#: Real SDK exception instances, so the except-chain is tested against the
#: actual class hierarchy rather than a hand-rolled stand-in.
SDK_FAILURES = [
    pytest.param(anthropic.APITimeoutError(request=_REQUEST), id="timeout"),
    pytest.param(anthropic.APIConnectionError(request=_REQUEST), id="connection_lost"),
    pytest.param(
        anthropic.RateLimitError("rate limited", response=_response(429), body=None),
        id="rate_limit_429",
    ),
    pytest.param(
        anthropic.InternalServerError("overloaded", response=_response(529), body=None),
        id="overloaded_529",
    ),
    pytest.param(
        anthropic.APIStatusError("server error", response=_response(500), body=None),
        id="server_error_500",
    ),
    pytest.param(
        anthropic.AuthenticationError("bad key", response=_response(401), body=None),
        id="auth_401",
    ),
    pytest.param(
        anthropic.NotFoundError("no such model", response=_response(404), body=None),
        id="not_found_404",
    ),
    pytest.param(ValueError("a bug inside the client"), id="unexpected_client_bug"),
    pytest.param(RuntimeError("something nobody predicted"), id="unpredicted_exception"),
]


class RaisingSDK:
    """Stands in for `anthropic.Anthropic`, raising at the `messages.parse` call."""

    def __init__(self, exc: BaseException) -> None:
        self.messages = SimpleNamespace(parse=self._parse)
        self._exc = exc

    def _parse(self, **_kwargs):
        raise self._exc


class MalformedSDK:
    """Returns a structurally valid response object with unusable content."""

    def __init__(self, **attrs) -> None:
        self.messages = SimpleNamespace(parse=lambda **_kw: SimpleNamespace(**attrs))


class TestClientWrapsEveryFailure:
    @pytest.mark.parametrize("exc", SDK_FAILURES)
    def test_every_sdk_failure_becomes_one_error_type(self, exc: BaseException) -> None:
        """Callers must not have to know the SDK's exception taxonomy."""
        client = AnthropicDecisionClient(client=RaisingSDK(exc))
        with pytest.raises(LLMDecisionError):
            client.propose(txn())

    @pytest.mark.parametrize(
        "attrs, label",
        [
            ({"stop_reason": "refusal", "parsed_output": None}, "refusal"),
            ({"stop_reason": "end_turn", "parsed_output": None}, "unparseable_json"),
            ({"stop_reason": "max_tokens", "parsed_output": None}, "truncated_output"),
        ],
    )
    def test_malformed_responses_raise_rather_than_returning_junk(self, attrs, label) -> None:
        client = AnthropicDecisionClient(client=MalformedSDK(**attrs))
        with pytest.raises(LLMDecisionError):
            client.propose(txn())


class TestAgentDegradesSafely:
    @pytest.mark.parametrize("exc", SDK_FAILURES)
    def test_every_failure_degrades_to_the_safe_default(self, exc: BaseException) -> None:
        agent = RecoveryAgent(decision_client=AnthropicDecisionClient(client=RaisingSDK(exc)))
        outcome = agent.adjudicate(txn())

        assert outcome.source is DecisionSource.FALLBACK
        assert outcome.decision.action_taken is SAFE_DEFAULT
        assert outcome.decision.escalated_to_human is True
        assert outcome.error, "the failure reason must be recorded, not swallowed"

    def test_the_safe_default_never_moves_money(self) -> None:
        """A degraded row must not retry, discount, or churn on its own."""
        agent = RecoveryAgent(
            decision_client=AnthropicDecisionClient(client=RaisingSDK(RuntimeError("down")))
        )
        action = agent.decide(txn()).action_taken
        assert action not in {
            RecoveryAction.SILENT_RETRY,
            RecoveryAction.SCHEDULE_MANDATE_RETRY,
            RecoveryAction.SEND_DISCOUNT,
            RecoveryAction.HALT_AND_CHURN,
        }

    def test_an_out_of_vocabulary_action_is_refused(self) -> None:
        """Defence in depth behind the schema constraint."""

        class RogueClient:
            def propose(self, transaction):
                rogue = SimpleNamespace(
                    action=SimpleNamespace(
                        to_recovery_action=lambda: RecoveryAction.HALT_AND_CHURN
                    ),
                    rationale="a policy-owned action smuggled past the schema",
                    confidence=LLMConfidence.HIGH,
                )
                return ProposalEnvelope(proposal=rogue, raw_json="{}")

        outcome = RecoveryAgent(decision_client=RogueClient()).adjudicate(txn())
        assert outcome.source is DecisionSource.FALLBACK
        assert outcome.decision.action_taken is SAFE_DEFAULT

    def test_policy_resolved_rows_are_unaffected_by_an_outage(self) -> None:
        agent = RecoveryAgent(
            decision_client=AnthropicDecisionClient(client=RaisingSDK(RuntimeError("down")))
        )
        outcome = agent.adjudicate(txn(decline_code=DeclineCode.STOLEN_CARD))
        assert outcome.source is DecisionSource.POLICY
        assert outcome.decision.action_taken is RecoveryAction.EMAIL_FOR_NEW_CARD

    def test_the_safe_default_is_executable(self) -> None:
        """A fallback action with no executor would fail at dispatch time."""
        transaction = txn()
        agent = RecoveryAgent(
            decision_client=AnthropicDecisionClient(client=RaisingSDK(RuntimeError("down")))
        )
        result = execute(agent.decide(transaction), transaction)
        assert result.status == "simulated"
        assert result.action is SAFE_DEFAULT


class TestBatchSurvivesFailure:
    def _csv(self, path: Path, rows: int) -> Path:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(FIELDNAMES)
            for i in range(rows):
                writer.writerow([f"txn_res{i:09d}", "49.00", "insufficient_funds", "3", "1", "250.00"])
        return path

    @pytest.mark.parametrize("exc", SDK_FAILURES)
    def test_a_total_outage_does_not_kill_the_batch(self, exc, tmp_path: Path) -> None:
        csv_path = self._csv(tmp_path / f"in_{id(exc)}.csv", 6)
        log_path = tmp_path / f"log_{id(exc)}.jsonl"
        agent = RecoveryAgent(decision_client=AnthropicDecisionClient(client=RaisingSDK(exc)))

        with AuditLogger(log_path, fsync=False) as audit:
            report = run_batch(list(iter_rows(csv_path)), agent, audit, workers=4)

        assert report.processed == 6
        assert report.by_action[SAFE_DEFAULT.value] == 6
        assert verify_chain(log_path).ok

    def test_an_intermittent_outage_leaves_healthy_rows_untouched(self, tmp_path: Path) -> None:
        class Flaky:
            calls = 0

            def propose(self, transaction):
                Flaky.calls += 1
                if Flaky.calls % 2 == 1:
                    raise LLMDecisionError("API error 529: overloaded_error")
                return StubDecisionClient().propose(transaction)

        csv_path = self._csv(tmp_path / "in.csv", 10)
        log_path = tmp_path / "log.jsonl"
        with AuditLogger(log_path, fsync=False) as audit:
            report = run_batch(
                list(iter_rows(csv_path)), RecoveryAgent(decision_client=Flaky()), audit, workers=1
            )

        assert report.processed == 10
        assert report.by_source["fallback"] == 5
        assert report.by_source["llm"] == 5
        assert verify_chain(log_path).ok

    def test_every_degraded_row_is_auditable_and_recoverable(self, tmp_path: Path) -> None:
        """A degraded row must carry enough context to be re-run later."""
        csv_path = self._csv(tmp_path / "in.csv", 3)
        log_path = tmp_path / "log.jsonl"
        agent = RecoveryAgent(
            decision_client=AnthropicDecisionClient(
                client=RaisingSDK(anthropic.APITimeoutError(request=_REQUEST))
            )
        )
        with AuditLogger(log_path, fsync=False) as audit:
            run_batch(list(iter_rows(csv_path)), agent, audit, workers=2)

        degraded = [
            r for r in read_records(log_path)
            if r["event"] == "decision" and r["decision_source"] == "fallback"
        ]
        assert len(degraded) == 3
        for record in degraded:
            assert record["llm"]["invoked"] is False
            assert record["llm"]["error"], "the failure cause must be recorded"
            assert record["confidence_rationale"].startswith("NONE (degraded)")
            assert record["input"]["amount"] == "49.00", "the row is fully re-runnable"


# ===========================================================================
# 4. Demo badge classification
# ===========================================================================

from batch_runner import BatchEvent  # noqa: E402
from demo import BLOCKED, ESCALATED, FAILED, RECOVERED, DemoRun, classify  # noqa: E402


def _event(outcome) -> BatchEvent:
    return BatchEvent(kind="decision", row_number=1, outcome=outcome, transaction_id=outcome.transaction.id)


class TestDemoBadges:
    """Every row must get exactly one badge, and the precedence must hold."""

    def test_ingest_failure_is_an_exception(self) -> None:
        event = BatchEvent(kind="ingest_failure", row_number=1, error="bad amount")
        assert classify(event) is FAILED

    def test_policy_stop_is_blocked(self) -> None:
        outcome, _ = adjudicate(txn(contact_attempts=5))
        assert outcome.decision.action_taken is RecoveryAction.HALT_AND_CHURN
        assert classify(_event(outcome)) is BLOCKED

    def test_hard_decline_is_blocked_not_escalated(self) -> None:
        outcome, _ = adjudicate(txn(decline_code=DeclineCode.STOLEN_CARD))
        assert classify(_event(outcome)) is BLOCKED

    def test_sales_escalation_is_escalated(self) -> None:
        outcome, _ = adjudicate(txn(days_overdue=30, customer_ltv=Decimal("900.00")))
        assert classify(_event(outcome)) is ESCALATED

    def test_unknown_code_quarantine_is_escalated(self) -> None:
        transaction = FailedTransaction.from_raw(
            {
                "id": "txn_qa0000000007", "amount": "49.00", "decline_code": "novel_code",
                "days_overdue": "3", "contact_attempts": "0", "customer_ltv": "250.00",
            }
        )
        assert classify(_event(adjudicate(transaction)[0])) is ESCALATED

    def test_model_decision_is_recovered(self) -> None:
        outcome, _ = adjudicate(txn())
        assert outcome.source is DecisionSource.LLM
        assert classify(_event(outcome)) is RECOVERED

    def test_a_degraded_row_is_an_exception_not_an_escalation(self) -> None:
        """Precedence: it reached a human because the system failed."""
        agent = RecoveryAgent(
            decision_client=AnthropicDecisionClient(client=RaisingSDK(RuntimeError("down")))
        )
        outcome = agent.adjudicate(txn())
        assert outcome.decision.escalated_to_human is True, "would match ESCALATED on its own"
        assert classify(_event(outcome)) is FAILED

    def test_every_badge_is_reachable_from_the_stress_corpus(self, tmp_path: Path) -> None:
        """The demo's four states are all exercised by the shipped corpus."""
        csv_path = _write_stress_csv(tmp_path / "stress.csv")
        state = DemoRun(total_rows=25)
        agent = RecoveryAgent(decision_client=StubDecisionClient())
        with AuditLogger(tmp_path / "demo.jsonl", fsync=False) as audit:
            run_batch(
                list(iter_rows(csv_path)), agent, audit, workers=2, lenient=True,
                on_event=state.record,
            )
        assert set(state.counts) == {RECOVERED, BLOCKED, ESCALATED, FAILED}
        assert sum(state.counts.values()) == 25

    def test_counts_and_at_risk_track_the_batch(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "in.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(FIELDNAMES)
            for i in range(4):
                writer.writerow([f"txn_demo{i:08d}", "25.00", "insufficient_funds", "3", "1", "250.00"])

        state = DemoRun(total_rows=4)
        agent = RecoveryAgent(decision_client=StubDecisionClient())
        with AuditLogger(tmp_path / "demo.jsonl", fsync=False) as audit:
            run_batch(list(iter_rows(csv_path)), agent, audit, workers=1, on_event=state.record)

        assert sum(state.counts.values()) == 4
        assert state.at_risk == Decimal("100.00")
        assert len(state.rows) == 4


# ===========================================================================
# 5. Hackathon capabilities: root cause, retry sequencing, promise-to-pay
# ===========================================================================

from datetime import date as _date, datetime as _dt, timedelta as _td, timezone as _tz  # noqa: E402

from agent import (  # noqa: E402
    NON_RETRYABLE_CAUSES,
    MandateNotRetryable,
    MandateRetrySequencer,
)
from models import (  # noqa: E402
    DECLINE_ROOT_CAUSE,
    DeclineRootCause,
    RecoveryDecision,
    RecoveryStatus,
    RetrySchedule,
    RetryStrategy,
)

AS_OF = _dt(2026, 8, 22, 14, 30, tzinfo=_tz.utc)  # a Saturday, mid-month


class TestRootCauseMapping:
    """Every decline code must classify on the root-cause axis too."""

    def test_every_decline_code_has_a_root_cause(self) -> None:
        assert set(DECLINE_ROOT_CAUSE) == set(DeclineCode)

    @pytest.mark.parametrize(
        "code, expected",
        [
            (DeclineCode.INSUFFICIENT_FUNDS, DeclineRootCause.INSUFFICIENT_BALANCE),
            (DeclineCode.ISSUER_NOT_AVAILABLE, DeclineRootCause.ISSUER_DOWNTIME),
            (DeclineCode.TRY_AGAIN_LATER, DeclineRootCause.ISSUER_DOWNTIME),
            (DeclineCode.EXPIRED_CARD, DeclineRootCause.MANDATE_EXPIRED),
            (DeclineCode.REVOKED_AUTHORIZATION, DeclineRootCause.MANDATE_REVOKED),
            (DeclineCode.AUTHENTICATION_REQUIRED, DeclineRootCause.USER_AUTHENTICATION_FAILED),
            (DeclineCode.STOLEN_CARD, DeclineRootCause.CREDENTIAL_COMPROMISED),
            (DeclineCode.INVALID_ACCOUNT, DeclineRootCause.ACCOUNT_CLOSED),
            (DeclineCode.UNKNOWN, DeclineRootCause.UNKNOWN),
        ],
    )
    def test_named_mappings(self, code, expected) -> None:
        assert txn(decline_code=code).decline_root_cause is expected

    def test_root_cause_is_orthogonal_to_recoverability(self) -> None:
        """Soft/hard and root cause answer different questions."""
        soft_causes = {txn(decline_code=c).decline_root_cause for c in SOFT_DECLINE_CODES}
        hard_causes = {txn(decline_code=c).decline_root_cause for c in HARD_DECLINE_CODES}
        assert soft_causes and hard_causes
        assert not soft_causes & hard_causes, "a cause must not straddle both classes"

    def test_root_cause_reaches_the_audit_record(self, tmp_path: Path) -> None:
        log = tmp_path / "audit.jsonl"
        with AuditLogger(log, fsync=False) as audit:
            audit.log(adjudicate(txn(decline_code=DeclineCode.ISSUER_NOT_AVAILABLE))[0], 1)
        record = next(read_records(log))
        assert record["root_cause_analysis"]["decline_root_cause"] == "ISSUER_DOWNTIME"
        assert record["input"]["decline_root_cause"] == "ISSUER_DOWNTIME"


class TestMandateRetrySequencer:
    """Recoverability decides whether to retry; root cause decides when."""

    seq = MandateRetrySequencer()

    def test_empty_balance_waits_for_the_next_payday_at_0900(self) -> None:
        schedule = self.seq.sequence(txn(decline_code=DeclineCode.INSUFFICIENT_FUNDS), AS_OF)
        assert schedule.strategy is RetryStrategy.POST_SALARY_WINDOW
        assert schedule.scheduled_for == _dt(2026, 9, 1, 9, 0, tzinfo=_tz.utc)
        assert schedule.scheduled_for.day in self.seq.salary_days

    @pytest.mark.parametrize(
        "as_of, expected",
        [
            (_dt(2026, 8, 22, 14, 30, tzinfo=_tz.utc), _dt(2026, 9, 1, 9, 0, tzinfo=_tz.utc)),
            (_dt(2026, 8, 3, 10, 0, tzinfo=_tz.utc), _dt(2026, 8, 15, 9, 0, tzinfo=_tz.utc)),
            (_dt(2026, 8, 15, 8, 0, tzinfo=_tz.utc), _dt(2026, 8, 15, 9, 0, tzinfo=_tz.utc)),
            (_dt(2026, 8, 15, 10, 0, tzinfo=_tz.utc), _dt(2026, 9, 1, 9, 0, tzinfo=_tz.utc)),
        ],
        ids=["mid_month", "before_15th", "on_15th_before_0900", "on_15th_after_0900"],
    )
    def test_payday_boundary_is_the_next_one_strictly_ahead(self, as_of, expected) -> None:
        schedule = self.seq.sequence(txn(decline_code=DeclineCode.INSUFFICIENT_FUNDS), as_of)
        assert schedule.scheduled_for == expected
        assert schedule.scheduled_for > as_of

    def test_processing_error_retries_immediately(self) -> None:
        schedule = self.seq.sequence(txn(decline_code=DeclineCode.PROCESSING_ERROR), AS_OF)
        assert schedule.strategy is RetryStrategy.IMMEDIATE
        assert schedule.backoff_hours == 0.0

    @pytest.mark.parametrize(
        "code, strategy, hours",
        [
            (DeclineCode.ISSUER_NOT_AVAILABLE, RetryStrategy.COOLING_PERIOD, 6),
            (DeclineCode.DO_NOT_HONOR, RetryStrategy.COOLING_PERIOD, 24),
            (DeclineCode.CARD_VELOCITY_EXCEEDED, RetryStrategy.COOLING_PERIOD, 24),
            (DeclineCode.AUTHENTICATION_REQUIRED, RetryStrategy.POST_AUTHENTICATION_WINDOW, 48),
        ],
    )
    def test_cooling_windows_match_the_root_cause(self, code, strategy, hours) -> None:
        schedule = self.seq.sequence(txn(decline_code=code), AS_OF)
        assert schedule.strategy is strategy
        assert schedule.backoff_hours == float(hours)

    def test_immediate_and_payday_windows_differ_by_orders_of_magnitude(self) -> None:
        """The contrast the sequencer exists to draw."""
        now = self.seq.sequence(txn(decline_code=DeclineCode.PROCESSING_ERROR), AS_OF)
        payday = self.seq.sequence(txn(decline_code=DeclineCode.INSUFFICIENT_FUNDS), AS_OF)
        assert now.backoff_hours == 0.0
        assert payday.backoff_hours > 200

    @pytest.mark.parametrize("code", HARD_DECLINE_CODES, ids=lambda c: c.value)
    def test_dead_mandates_are_refused_a_window(self, code) -> None:
        assert txn(decline_code=code).decline_root_cause in NON_RETRYABLE_CAUSES
        with pytest.raises(MandateNotRetryable):
            self.seq.sequence(txn(decline_code=code), AS_OF)

    def test_attempt_number_follows_the_contact_count(self) -> None:
        schedule = self.seq.sequence(txn(contact_attempts=2), AS_OF)
        assert schedule.attempt_number == 3

    def test_window_is_never_in_the_past(self) -> None:
        for code in SOFT_DECLINE_CODES:
            schedule = self.seq.sequence(txn(decline_code=code), AS_OF)
            assert schedule.scheduled_for >= schedule.computed_at

    def test_schedule_records_its_own_reference_instant(self) -> None:
        """An auditor must be able to re-derive the backoff a year later."""
        schedule = self.seq.sequence(txn(), AS_OF)
        assert schedule.computed_at == AS_OF
        assert schedule.basis and len(schedule.basis) >= 10

    def test_thresholds_are_configurable(self) -> None:
        custom = MandateRetrySequencer(salary_days=(25,), retry_hour=6, velocity_cooling_hours=72)
        payday = custom.sequence(txn(decline_code=DeclineCode.INSUFFICIENT_FUNDS), AS_OF)
        assert payday.scheduled_for == _dt(2026, 8, 25, 6, 0, tzinfo=_tz.utc)
        velocity = custom.sequence(txn(decline_code=DeclineCode.CARD_VELOCITY_EXCEEDED), AS_OF)
        assert velocity.backoff_hours == 72.0

    def test_naive_datetimes_are_refused(self) -> None:
        """A naive instant means different moments in different places."""
        with pytest.raises(Exception):
            RetrySchedule(
                strategy=RetryStrategy.IMMEDIATE,
                computed_at=_dt(2026, 8, 22, 12, 0),
                scheduled_for=_dt(2026, 8, 22, 12, 0),
                attempt_number=1,
                basis="a naive datetime should not validate",
            )


class TestScheduledRetryDecision:
    def test_agent_attaches_a_window_to_a_model_chosen_retry(self) -> None:
        outcome = RecoveryAgent(
            decision_client=SpyClient(LLMAction.SCHEDULE_MANDATE_RETRY)
        ).adjudicate(txn(decline_code=DeclineCode.INSUFFICIENT_FUNDS), AS_OF)
        decision = outcome.decision
        assert decision.action_taken is RecoveryAction.SCHEDULE_MANDATE_RETRY
        assert decision.retry_schedule is not None
        assert decision.retry_schedule.strategy is RetryStrategy.POST_SALARY_WINDOW
        assert decision.status is RecoveryStatus.RETRY_SCHEDULED

    def test_the_model_never_supplies_the_date(self) -> None:
        """Dates are arithmetic; the model picks the action, code picks the window."""
        assert "retry_schedule" not in LLMRecoveryProposal.model_fields
        assert "scheduled_for" not in LLMRecoveryProposal.model_fields

    def test_a_scheduled_retry_without_a_window_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="requires a retry_schedule"):
            RecoveryDecision(
                transaction_id="txn_qa0000000010",
                action_taken=RecoveryAction.SCHEDULE_MANDATE_RETRY,
                rationale="a scheduled retry with no date to act on",
            )

    @pytest.mark.parametrize(
        "action",
        [RecoveryAction.HALT_AND_CHURN, RecoveryAction.SILENT_RETRY, RecoveryAction.SEND_DISCOUNT],
    )
    def test_a_window_on_a_non_scheduling_action_is_rejected(self, action) -> None:
        schedule = MandateRetrySequencer().sequence(txn(), AS_OF)
        with pytest.raises(ValidationError, match="only valid for schedule_mandate_retry"):
            RecoveryDecision(
                transaction_id="txn_qa0000000011",
                action_taken=action,
                rationale="a window on an action that never retries",
                escalated_to_human=False,
                retry_schedule=schedule,
            )

    def test_window_reaches_the_audit_record(self, tmp_path: Path) -> None:
        log = tmp_path / "audit.jsonl"
        agent = RecoveryAgent(decision_client=SpyClient(LLMAction.SCHEDULE_MANDATE_RETRY))
        with AuditLogger(log, fsync=False) as audit:
            audit.log(agent.adjudicate(txn(), AS_OF), 1)
        block = next(read_records(log))["retry_sequencing"]
        assert block["scheduled"] is True
        assert block["strategy"] == RetryStrategy.POST_SALARY_WINDOW.value
        assert block["scheduled_for"].startswith("2026-09-01T09:00")
        assert block["backoff_hours"] > 0 and block["attempt_number"] >= 1
        assert block["basis"]


class TestPromiseToPay:
    """Outreach that secured a payment date must suspend automated dunning."""

    def promised(self, days_ahead: int, **kw):
        return txn(promised_payment_date=(AS_OF.date() + _td(days=days_ahead)), **kw)

    def test_a_live_promise_yields_promise_to_pay_pending(self) -> None:
        outcome, spy = adjudicate_at(self.promised(6))
        decision = outcome.decision
        assert decision.status is RecoveryStatus.PROMISE_TO_PAY_PENDING
        assert decision.action_taken is RecoveryAction.SCHEDULE_MANDATE_RETRY
        assert outcome.rule_name == "promise_to_pay_outstanding"
        assert spy.calls == [], "a promised account must not be handed to the model"

    def test_the_retry_lands_on_the_promised_date(self) -> None:
        outcome, _ = adjudicate_at(self.promised(6))
        schedule = outcome.decision.retry_schedule
        assert schedule is not None
        assert schedule.strategy is RetryStrategy.CUSTOMER_PROMISED_DATE
        assert schedule.scheduled_for.date() == AS_OF.date() + _td(days=6)
        assert schedule.scheduled_for.hour == 9

    def test_a_promise_dated_today_is_still_live(self) -> None:
        """The customer has until the end of the day they named."""
        outcome, _ = adjudicate_at(self.promised(0))
        assert outcome.decision.status is RecoveryStatus.PROMISE_TO_PAY_PENDING

    @pytest.mark.parametrize("days_ago", [1, 7, 30])
    def test_a_broken_promise_does_not_hold_dunning(self, days_ago: int) -> None:
        outcome, _ = adjudicate_at(self.promised(-days_ago, contact_attempts=4))
        assert outcome.decision.status is not RecoveryStatus.PROMISE_TO_PAY_PENDING
        assert outcome.rule_name == "contact_fatigue_exhausted"

    def test_a_promise_outranks_fatigue_and_escalation(self) -> None:
        """The false positive this rule exists to prevent."""
        outcome, _ = adjudicate_at(
            self.promised(5, contact_attempts=6, days_overdue=90, customer_ltv=Decimal("40000.00"))
        )
        assert outcome.decision.status is RecoveryStatus.PROMISE_TO_PAY_PENDING

    def test_a_dead_card_still_outranks_a_promise(self) -> None:
        """Re-presenting a stolen card on the promised date would just fail."""
        outcome, _ = adjudicate_at(self.promised(5, decline_code=DeclineCode.STOLEN_CARD))
        assert outcome.decision.action_taken is RecoveryAction.EMAIL_FOR_NEW_CARD
        assert outcome.rule_name == "hard_decline_terminal"

    def test_no_promise_field_means_business_as_usual(self) -> None:
        outcome, _ = adjudicate_at(txn(contact_attempts=4))
        assert outcome.decision.status is RecoveryStatus.CLOSED_CHURNED

    def test_promise_status_reaches_the_audit_record(self, tmp_path: Path) -> None:
        log = tmp_path / "audit.jsonl"
        agent = RecoveryAgent(decision_client=SpyClient())
        with AuditLogger(log, fsync=False) as audit:
            audit.log(agent.adjudicate(self.promised(4), AS_OF), 1)
        record = next(read_records(log))
        assert record["recovery_status"] == "PROMISE_TO_PAY_PENDING"
        assert record["retry_sequencing"]["strategy"] == "CUSTOMER_PROMISED_DATE"
        assert "promise to pay" in record["confidence_rationale"].lower()


class TestBatchIsAnchoredToOneInstant:
    def test_every_row_is_judged_against_the_same_as_of(self, tmp_path: Path) -> None:
        """A long batch must not drift across a day boundary mid-run."""
        csv_path = tmp_path / "in.csv"
        promised = (AS_OF.date() + _td(days=3)).isoformat()
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(FIELDNAMES + ["promised_payment_date"])
            for i in range(6):
                writer.writerow(
                    [f"txn_anch{i:08d}", "49.00", "insufficient_funds", "3", "1", "250.00", promised]
                )

        log = tmp_path / "audit.jsonl"
        agent = RecoveryAgent(decision_client=StubDecisionClient())
        with AuditLogger(log, fsync=False) as audit:
            report = run_batch(
                list(iter_rows(csv_path)), agent, audit, workers=4, as_of=AS_OF
            )

        assert report.as_of == AS_OF
        targets = {
            r["retry_sequencing"]["scheduled_for"]
            for r in read_records(log)
            if r["event"] == "decision"
        }
        assert len(targets) == 1, "identical rows must get one identical window"
        assert report.by_status["PROMISE_TO_PAY_PENDING"] == 6

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_an_empty_promise_column_means_no_promise(self, blank: str) -> None:
        """Optional CSV columns arrive as "", never as None."""
        row = {
            "id": "txn_qa0000000012", "amount": "49.00",
            "decline_code": "insufficient_funds", "days_overdue": "3",
            "contact_attempts": "0", "customer_ltv": "250.00",
            "promised_payment_date": blank,
        }
        assert FailedTransaction.from_raw(row).promised_payment_date is None
        assert FailedTransaction(**row).promised_payment_date is None

    def test_the_shipped_fixture_round_trips(self) -> None:
        """Guards the generator and the schema against drifting apart."""
        fixture = Path(__file__).resolve().parents[1] / "data" / "failed_payments.csv"
        if not fixture.exists():  # pragma: no cover - generated artefact
            pytest.skip("fixture not generated")
        with fixture.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        parsed = [FailedTransaction.from_raw(r) for r in rows]
        assert len(parsed) == len(rows) == 100
        assert any(t.promised_payment_date for t in parsed), "fixture must cover promises"
        assert any(t.promised_payment_date is None for t in parsed)
