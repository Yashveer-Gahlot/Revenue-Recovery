"""Core domain schemas for the AI Revenue Recovery system.

This module is the single source of truth for:

* the payment-gateway decline taxonomy (soft vs. hard declines),
* the shape of a :class:`FailedTransaction` ingested from the payments ledger,
* the shape of a :class:`RecoveryDecision` emitted by the recovery agent.

Everything downstream -- the synthetic data generator, the decision engine, the
evaluation harness -- imports from here so that a change to the taxonomy
propagates to every consumer instead of drifting across modules.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from enum import Enum
import re
from datetime import date, datetime, timezone
from types import MappingProxyType
from typing import Any, ClassVar, Mapping, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
    model_validator,
)

__all__ = [
    "DeclineType",
    "DeclineCode",
    "RecoveryAction",
    "LLMAction",
    "LLMConfidence",
    "FailedTransaction",
    "RecoveryDecision",
    "LLMRecoveryProposal",
    "LLM_ELIGIBLE_ACTIONS",
    "SOFT_DECLINE_CODES",
    "HARD_DECLINE_CODES",
    "DECLINE_TAXONOMY",
    "DECLINE_ROOT_CAUSE",
    "DeclineRootCause",
    "RecoveryStatus",
    "RetryStrategy",
    "RetrySchedule",
    "DECLINE_CODE_ALIASES",
]


#: Transaction ids are opaque processor tokens; anything else is either a data
#: error or an injection attempt.
_SAFE_ID = re.compile(r"[A-Za-z0-9_-]{3,64}")


# ---------------------------------------------------------------------------
# Decline taxonomy
# ---------------------------------------------------------------------------


class DeclineType(str, Enum):
    """Recoverability class of a decline.

    ``SOFT`` declines are transient: the credential is still valid and a retry
    (immediate, scheduled, or after customer contact) can succeed.
    ``UNKNOWN`` is neither: the gateway sent a code this system has never seen.
    It must never be guessed into SOFT (which would retry a possibly dead or
    fraudulent credential) nor into HARD (which would tell a customer with a
    perfectly good card that it is dead). It routes to a human.
    ``HARD`` declines are terminal for that credential: no retry against the
    same card will ever succeed, so recovery requires a new payment method or
    write-off. Retrying a hard decline burns interchange fees and pushes the
    merchant toward card-network excessive-retry penalties.
    """

    SOFT = "soft"
    HARD = "hard"
    UNKNOWN = "unknown"


class DeclineCode(str, Enum):
    """Payment-gateway decline codes, modelled on Stripe/Adyen response codes."""

    # -- Soft / retryable -------------------------------------------------
    INSUFFICIENT_FUNDS = "insufficient_funds"
    DO_NOT_HONOR = "do_not_honor"
    PROCESSING_ERROR = "processing_error"
    ISSUER_NOT_AVAILABLE = "issuer_not_available"
    CARD_VELOCITY_EXCEEDED = "card_velocity_exceeded"
    AUTHENTICATION_REQUIRED = "authentication_required"
    TRY_AGAIN_LATER = "try_again_later"
    WITHDRAWAL_COUNT_LIMIT_EXCEEDED = "withdrawal_count_limit_exceeded"

    # -- Hard / terminal for this credential -------------------------------
    STOLEN_CARD = "stolen_card"
    LOST_CARD = "lost_card"
    EXPIRED_CARD = "expired_card"
    PICKUP_CARD = "pickup_card"
    REVOKED_AUTHORIZATION = "revoked_authorization"
    INVALID_ACCOUNT = "invalid_account"
    FRAUDULENT = "fraudulent"

    #: Sentinel for a code the gateway sent that this system does not know.
    UNKNOWN = "unknown_decline"

    @property
    def decline_type(self) -> DeclineType:
        """Recoverability class for this code."""
        return DECLINE_TAXONOMY[self]

    @classmethod
    def coerce(cls, raw: object) -> "DeclineCode":
        """Map a gateway's raw code onto the taxonomy, quarantining novelties.

        Processors do not agree on spelling and add codes without notice, so
        this normalises case and whitespace and resolves known synonyms
        (``card_expired`` -> ``expired_card``). Anything still unrecognised
        becomes :attr:`UNKNOWN` rather than being force-fit into SOFT or HARD:
        a guess in either direction is a customer-visible error.
        """
        text = str(raw or "").strip().lower()
        if not text:
            return cls.UNKNOWN
        try:
            return cls(text)
        except ValueError:
            return DECLINE_CODE_ALIASES.get(text, cls.UNKNOWN)

    @property
    def is_soft(self) -> bool:
        return self.decline_type is DeclineType.SOFT

    @property
    def is_hard(self) -> bool:
        return self.decline_type is DeclineType.HARD


#: Authoritative code -> recoverability mapping.
#:
#: ``expired_card`` is deliberately classified HARD: the stored credential can
#: never authorize again. It is *recoverable at the customer level* (via a
#: network account updater or a card-update request) but it is **not
#: retryable**, and conflating those two is the classic dunning bug that
#: produces retry storms against dead cards.
DECLINE_TAXONOMY: Mapping[DeclineCode, DeclineType] = MappingProxyType(
    {
        DeclineCode.UNKNOWN: DeclineType.UNKNOWN,
        DeclineCode.INSUFFICIENT_FUNDS: DeclineType.SOFT,
        DeclineCode.DO_NOT_HONOR: DeclineType.SOFT,
        DeclineCode.PROCESSING_ERROR: DeclineType.SOFT,
        DeclineCode.ISSUER_NOT_AVAILABLE: DeclineType.SOFT,
        DeclineCode.CARD_VELOCITY_EXCEEDED: DeclineType.SOFT,
        DeclineCode.AUTHENTICATION_REQUIRED: DeclineType.SOFT,
        DeclineCode.TRY_AGAIN_LATER: DeclineType.SOFT,
        DeclineCode.WITHDRAWAL_COUNT_LIMIT_EXCEEDED: DeclineType.SOFT,
        DeclineCode.STOLEN_CARD: DeclineType.HARD,
        DeclineCode.LOST_CARD: DeclineType.HARD,
        DeclineCode.EXPIRED_CARD: DeclineType.HARD,
        DeclineCode.PICKUP_CARD: DeclineType.HARD,
        DeclineCode.REVOKED_AUTHORIZATION: DeclineType.HARD,
        DeclineCode.INVALID_ACCOUNT: DeclineType.HARD,
        DeclineCode.FRAUDULENT: DeclineType.HARD,
    }
)

#: Synonyms real gateways emit for codes already in the taxonomy. Keeping this
#: separate from the enum means the canonical vocabulary stays small while
#: ingestion tolerates the spelling drift between processors.
DECLINE_CODE_ALIASES: Mapping[str, DeclineCode] = MappingProxyType(
    {
        "card_expired": DeclineCode.EXPIRED_CARD,
        "expired": DeclineCode.EXPIRED_CARD,
        "account_closed": DeclineCode.INVALID_ACCOUNT,
        "closed_account": DeclineCode.INVALID_ACCOUNT,
        "no_account": DeclineCode.INVALID_ACCOUNT,
        "card_stolen": DeclineCode.STOLEN_CARD,
        "card_lost": DeclineCode.LOST_CARD,
        "lost_or_stolen": DeclineCode.STOLEN_CARD,
        "do_not_honour": DeclineCode.DO_NOT_HONOR,  # British spelling
        "insufficient_balance": DeclineCode.INSUFFICIENT_FUNDS,
        "nsf": DeclineCode.INSUFFICIENT_FUNDS,
        "issuer_unavailable": DeclineCode.ISSUER_NOT_AVAILABLE,
        "velocity_exceeded": DeclineCode.CARD_VELOCITY_EXCEEDED,
        "three_d_secure_required": DeclineCode.AUTHENTICATION_REQUIRED,
        "fraudulent_transaction": DeclineCode.FRAUDULENT,
    }
)

SOFT_DECLINE_CODES: tuple[DeclineCode, ...] = tuple(
    code for code, kind in DECLINE_TAXONOMY.items() if kind is DeclineType.SOFT
)
HARD_DECLINE_CODES: tuple[DeclineCode, ...] = tuple(
    code for code, kind in DECLINE_TAXONOMY.items() if kind is DeclineType.HARD
)

# Fail fast at import time if a new enum member is added without a taxonomy entry.
_missing = set(DeclineCode) - set(DECLINE_TAXONOMY)
if _missing:  # pragma: no cover - guards developer error, not runtime input
    raise RuntimeError(
        "DECLINE_TAXONOMY is missing entries for: "
        + ", ".join(sorted(code.value for code in _missing))
    )


class DeclineRootCause(str, Enum):
    """Why the payment actually failed, independent of recoverability.

    ``DeclineType`` answers "can this credential be retried?"; the root cause
    answers "what went wrong?". They are orthogonal and both are needed:
    recoverability decides *whether* to retry, the root cause decides *when* --
    an issuer outage clears in minutes, an empty balance clears on payday, and
    an expired mandate never clears without customer action.

    This is the Root Cause Analysis dimension of the system, logged on every
    transaction and carried into the audit trail.
    """

    ISSUER_DOWNTIME = "ISSUER_DOWNTIME"
    INSUFFICIENT_BALANCE = "INSUFFICIENT_BALANCE"
    MANDATE_EXPIRED = "MANDATE_EXPIRED"
    MANDATE_REVOKED = "MANDATE_REVOKED"
    USER_AUTHENTICATION_FAILED = "USER_AUTHENTICATION_FAILED"
    ISSUER_POLICY_DECLINE = "ISSUER_POLICY_DECLINE"
    VELOCITY_LIMIT_EXCEEDED = "VELOCITY_LIMIT_EXCEEDED"
    PROCESSING_ERROR = "PROCESSING_ERROR"
    CREDENTIAL_COMPROMISED = "CREDENTIAL_COMPROMISED"
    ACCOUNT_CLOSED = "ACCOUNT_CLOSED"
    UNKNOWN = "UNKNOWN"


#: Every decline code maps to exactly one root cause. Kept beside the
#: recoverability taxonomy so a new decline code cannot be added without
#: classifying it on both axes -- the import-time check below enforces that.
DECLINE_ROOT_CAUSE: Mapping[DeclineCode, DeclineRootCause] = MappingProxyType(
    {
        DeclineCode.INSUFFICIENT_FUNDS: DeclineRootCause.INSUFFICIENT_BALANCE,
        DeclineCode.DO_NOT_HONOR: DeclineRootCause.ISSUER_POLICY_DECLINE,
        DeclineCode.PROCESSING_ERROR: DeclineRootCause.PROCESSING_ERROR,
        DeclineCode.ISSUER_NOT_AVAILABLE: DeclineRootCause.ISSUER_DOWNTIME,
        DeclineCode.CARD_VELOCITY_EXCEEDED: DeclineRootCause.VELOCITY_LIMIT_EXCEEDED,
        DeclineCode.AUTHENTICATION_REQUIRED: DeclineRootCause.USER_AUTHENTICATION_FAILED,
        DeclineCode.TRY_AGAIN_LATER: DeclineRootCause.ISSUER_DOWNTIME,
        DeclineCode.WITHDRAWAL_COUNT_LIMIT_EXCEEDED: DeclineRootCause.VELOCITY_LIMIT_EXCEEDED,
        DeclineCode.STOLEN_CARD: DeclineRootCause.CREDENTIAL_COMPROMISED,
        DeclineCode.LOST_CARD: DeclineRootCause.CREDENTIAL_COMPROMISED,
        DeclineCode.EXPIRED_CARD: DeclineRootCause.MANDATE_EXPIRED,
        DeclineCode.PICKUP_CARD: DeclineRootCause.CREDENTIAL_COMPROMISED,
        DeclineCode.REVOKED_AUTHORIZATION: DeclineRootCause.MANDATE_REVOKED,
        DeclineCode.INVALID_ACCOUNT: DeclineRootCause.ACCOUNT_CLOSED,
        DeclineCode.FRAUDULENT: DeclineRootCause.CREDENTIAL_COMPROMISED,
        DeclineCode.UNKNOWN: DeclineRootCause.UNKNOWN,
    }
)

_missing_cause = set(DeclineCode) - set(DECLINE_ROOT_CAUSE)
if _missing_cause:  # pragma: no cover - guards developer error
    raise RuntimeError(
        "DECLINE_ROOT_CAUSE is missing entries for: "
        + ", ".join(sorted(code.value for code in _missing_cause))
    )


class RecoveryStatus(str, Enum):
    """Where a transaction stands after a decision has been made.

    The action says what the system did; the status says what the account is
    now waiting on. They are not the same question -- two accounts can both get
    ``SCHEDULE_MANDATE_RETRY`` while one is waiting on a payday window and the
    other on a date the customer personally committed to.
    """

    RETRY_IN_FLIGHT = "RETRY_IN_FLIGHT"
    RETRY_SCHEDULED = "RETRY_SCHEDULED"
    #: Outreach succeeded and the customer committed to pay on a future date.
    #: Automated dunning is suspended until that date passes.
    PROMISE_TO_PAY_PENDING = "PROMISE_TO_PAY_PENDING"
    AWAITING_CUSTOMER_ACTION = "AWAITING_CUSTOMER_ACTION"
    AWAITING_HUMAN_REVIEW = "AWAITING_HUMAN_REVIEW"
    CLOSED_CHURNED = "CLOSED_CHURNED"


class RetryStrategy(str, Enum):
    """How the mandate retry sequencer chose its backoff window."""

    IMMEDIATE = "IMMEDIATE"
    POST_SALARY_WINDOW = "POST_SALARY_WINDOW"
    COOLING_PERIOD = "COOLING_PERIOD"
    POST_AUTHENTICATION_WINDOW = "POST_AUTHENTICATION_WINDOW"
    CUSTOMER_PROMISED_DATE = "CUSTOMER_PROMISED_DATE"


class RecoveryAction(str, Enum):
    """The closed set of actions the recovery system is allowed to take.

    Keeping this closed (rather than free-text) is what makes the output
    auditable and safely executable by downstream automation.

    The set is split across two tiers of authority:

    * **Policy-owned** -- ``EMAIL_FOR_NEW_CARD``, ``HALT_AND_CHURN``,
      ``ESCALATE_TO_SALES``, ``HALT_FOR_MANUAL_REVIEW``. Emitted only by the
      deterministic policy engine or the degraded-mode fallback.
      Each is terminal, costly, or commits a human being, so it must be
      decided by reviewable code rather than by a model.
    * **Model-owned** -- ``SILENT_RETRY``, ``SEND_DISCOUNT``, ``SCHEDULE_MANDATE_RETRY``.
      Reversible, low-blast-radius actions on soft declines that already
      cleared every guardrail. This is the only tier the LLM can choose from,
      and the constraint is enforced by the JSON schema it responds under,
      not by asking it nicely in a prompt.
    """

    # -- Policy-owned (deterministic, never model-selected) -----------------
    EMAIL_FOR_NEW_CARD = "email_for_new_card"
    HALT_AND_CHURN = "halt_and_churn"
    ESCALATE_TO_SALES = "escalate_to_sales"
    HALT_FOR_MANUAL_REVIEW = "halt_for_manual_review"

    # -- Model-owned (selected by the LLM within the guardrails) -----------
    SILENT_RETRY = "silent_retry"
    SEND_DISCOUNT = "send_discount"
    SCHEDULE_MANDATE_RETRY = "schedule_mandate_retry"


class LLMAction(str, Enum):
    """The strict subset of actions the LLM may return.

    This exists so the constraint lives in the response *schema*: the model is
    structurally incapable of emitting ``halt_and_churn`` or
    ``escalate_to_sales``, rather than merely instructed not to. Every member
    must have an identically-valued :class:`RecoveryAction` counterpart.
    """

    SILENT_RETRY = "silent_retry"
    SEND_DISCOUNT = "send_discount"
    SCHEDULE_MANDATE_RETRY = "schedule_mandate_retry"

    def to_recovery_action(self) -> RecoveryAction:
        """Widen to the full action vocabulary."""
        return RecoveryAction(self.value)


#: Actions the LLM tier is permitted to produce, for defence-in-depth checks
#: on the agent side even though the schema already constrains the model.
LLM_ELIGIBLE_ACTIONS: frozenset[RecoveryAction] = frozenset(
    RecoveryAction(action.value) for action in LLMAction
)


# ---------------------------------------------------------------------------
# Domain models
# ---------------------------------------------------------------------------


class RetrySchedule(BaseModel):
    """A computed mandate-retry window.

    Self-contained on purpose: it records the reference instant the window was
    computed from as well as the target, so an auditor reading the record a
    year later can re-derive the backoff without knowing when the batch ran.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    strategy: RetryStrategy = Field(..., description="Which sequencing rule produced this window.")
    computed_at: datetime = Field(..., description="Reference instant the window was derived from.")
    scheduled_for: datetime = Field(..., description="When the mandate should be re-presented.")
    attempt_number: int = Field(..., ge=1, le=21, description="Which retry this will be.")
    basis: str = Field(
        ..., min_length=10, max_length=400,
        description="Why this window was chosen, in terms a reviewer can check.",
    )

    @field_validator("computed_at", "scheduled_for")
    @classmethod
    def _must_be_timezone_aware(cls, value: datetime) -> datetime:
        """Naive datetimes silently mean different instants in different places."""
        if value.tzinfo is None:
            raise ValueError("must be timezone-aware")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def _window_must_not_be_in_the_past(self) -> "RetrySchedule":
        if self.scheduled_for < self.computed_at:
            raise ValueError(
                f"scheduled_for {self.scheduled_for.isoformat()} precedes "
                f"computed_at {self.computed_at.isoformat()}"
            )
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def backoff_hours(self) -> float:
        """Hours between the decision and the retry. 0.0 means immediate."""
        return round((self.scheduled_for - self.computed_at).total_seconds() / 3600, 2)


class FailedTransaction(BaseModel):
    """A single failed payment awaiting a recovery decision."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        use_enum_values=False,
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    id: str = Field(
        ...,
        min_length=3,
        max_length=64,
        description="Stable transaction identifier from the payment processor.",
        examples=["txn_9f2c41ab77d0"],
    )
    amount: Decimal = Field(
        ...,
        gt=0,
        le=Decimal("1000000"),
        decimal_places=2,
        description="Failed charge amount in USD.",
        examples=[Decimal("49.00")],
    )
    decline_code: DeclineCode = Field(
        ...,
        description="Normalized decline reason returned by the gateway.",
    )
    days_overdue: int = Field(
        ...,
        ge=0,
        le=365,
        description="Days elapsed since the invoice due date.",
    )
    contact_attempts: int = Field(
        ...,
        ge=0,
        le=20,
        description="Dunning touches already sent for this transaction.",
    )
    customer_ltv: Decimal = Field(
        ...,
        ge=0,
        le=Decimal("10000000"),
        decimal_places=2,
        description="Realized lifetime value of the customer in USD.",
    )

    promised_payment_date: Optional[date] = Field(
        default=None,
        description=(
            "Date the customer committed to pay, when prior outreach secured a "
            "promise. A promise still in the future suspends automated dunning; "
            "one already in the past is a broken promise and does not."
        ),
    )
    raw_decline_code: Optional[str] = Field(
        default=None,
        max_length=128,
        description=(
            "The gateway's original decline code, retained whenever it differed "
            "from the canonical taxonomy value -- an audit record that shows only "
            "the normalised code cannot answer what the processor actually sent."
        ),
    )

    @classmethod
    def from_raw(cls, row: Mapping[str, Any]) -> "FailedTransaction":
        """Lenient ingestion for real gateway feeds.

        Normalises the decline code (case, whitespace, known synonyms) and
        quarantines anything still unrecognised as :attr:`DeclineCode.UNKNOWN`,
        preserving the original in ``raw_decline_code``. Every other field stays
        strict: a malformed amount is a data-quality incident, not something to
        paper over. Use the normal constructor when the feed is trusted and an
        unknown code should be rejected outright.
        """
        data = dict(row)
        raw = data.get("decline_code")
        coerced = DeclineCode.coerce(raw)
        data["decline_code"] = coerced
        if str(raw or "").strip().lower() != coerced.value:
            data["raw_decline_code"] = str(raw) if raw is not None else None
        return cls(**data)

    @field_validator("promised_payment_date", mode="before")
    @classmethod
    def _blank_promise_means_absent(cls, value: Any) -> Any:
        """Treat an empty CSV cell as "no promise", not as a malformed date.

        Every optional column in a CSV arrives as ``""`` rather than ``None``.
        Without this the common case -- no promise on file -- fails validation
        and the row is rejected, which is both wrong and silent enough to look
        like a data-quality problem rather than a schema one.
        """
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("amount", "customer_ltv")
    @classmethod
    def _canonical_money(cls, value: Decimal) -> Decimal:
        """Normalise monetary values to exactly two decimal places.

        Without this, ``Decimal("900")`` and ``Decimal("900.00")`` are the same
        money but serialise differently, so an audit record's own contents
        depend on how the caller happened to type the number. Financial records
        need one canonical representation.
        """
        if not value.is_finite():
            # NaN and +/-Infinity are rejected by the field constraints too, but
            # an explicit check keeps quantize() from raising InvalidOperation
            # and turns a crash into a readable validation error.
            raise ValueError("must be a finite decimal amount")
        return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    @field_validator("id")
    @classmethod
    def _id_must_be_a_safe_token(cls, value: str) -> str:
        """Constrain ids to a conservative token shape.

        Beyond catching blanks, this blocks spreadsheet-formula injection: an id
        beginning ``=``, ``+``, ``-``, or ``@`` becomes live formula content when
        an audit extract is opened in Excel or Sheets, which is a real
        exfiltration vector in finance workflows. Processor ids are opaque
        alphanumeric tokens, so nothing legitimate is lost by requiring that.
        """
        value = value.strip()
        if not value:
            raise ValueError("id must not be blank")
        if not _SAFE_ID.fullmatch(value):
            raise ValueError(
                "id must contain only letters, digits, hyphens, and underscores "
                f"(got {value!r})"
            )
        return value

    @computed_field  # type: ignore[prop-decorator]
    @property
    def decline_type(self) -> DeclineType:
        """Whether this decline is transient (soft) or terminal (hard)."""
        return self.decline_code.decline_type

    @computed_field  # type: ignore[prop-decorator]
    @property
    def decline_root_cause(self) -> DeclineRootCause:
        """Why the payment failed -- the Root Cause Analysis dimension.

        Computed rather than stored so it can never drift out of sync with the
        decline code, and emitted by ``model_dump`` so every audit record
        carries it without the caller having to remember.
        """
        return DECLINE_ROOT_CAUSE[self.decline_code]

    def has_live_promise(self, as_of: date) -> bool:
        """True when a customer promise is still outstanding on ``as_of``.

        A promise dated today counts as live: the customer has until the end of
        the day they named, and dunning them that morning would be a breach of
        the agreement the outreach secured.
        """
        return self.promised_payment_date is not None and self.promised_payment_date >= as_of

    @computed_field  # type: ignore[prop-decorator]
    @property
    def is_retryable(self) -> bool:
        """True when re-presenting the same credential can plausibly succeed."""
        return self.decline_code.is_soft

    @property
    def ltv_to_amount_ratio(self) -> float:
        """How much customer value is at risk per dollar of failed charge."""
        return float(self.customer_ltv / self.amount) if self.amount else 0.0

    #: Fields the system derives during ingestion rather than receiving from a
    #: gateway. They belong in the audit record but not in the input contract.
    INGESTION_ARTEFACTS: ClassVar[tuple[str, ...]] = ("raw_decline_code",)

    @classmethod
    def csv_fieldnames(cls) -> list[str]:
        """Column order used for the ``failed_payments.csv`` interchange file."""
        return [f for f in cls.model_fields if f not in cls.INGESTION_ARTEFACTS]

    def to_csv_row(self) -> dict[str, str]:
        """Flatten to primitive strings for :mod:`csv` writing.

        Derived from :meth:`csv_fieldnames` rather than listing the columns
        again: two hand-maintained lists of the same columns drift the moment a
        field is added, and the writer then silently emits a blank column.
        """
        row: dict[str, str] = {}
        for name in self.csv_fieldnames():
            value = getattr(self, name)
            if value is None:
                row[name] = ""
            elif isinstance(value, Decimal):
                row[name] = f"{value:.2f}"
            elif isinstance(value, Enum):
                row[name] = str(value.value)
            elif isinstance(value, date):
                row[name] = value.isoformat()
            else:
                row[name] = str(value)
        return row


def _status_for(
    action: RecoveryAction, strategy: "RetryStrategy | None" = None
) -> RecoveryStatus:
    """The one status that belongs to an action (and its retry strategy)."""
    if action is RecoveryAction.SCHEDULE_MANDATE_RETRY:
        if strategy is RetryStrategy.CUSTOMER_PROMISED_DATE:
            return RecoveryStatus.PROMISE_TO_PAY_PENDING
        return RecoveryStatus.RETRY_SCHEDULED
    return {
        RecoveryAction.SILENT_RETRY: RecoveryStatus.RETRY_IN_FLIGHT,
        RecoveryAction.SEND_DISCOUNT: RecoveryStatus.AWAITING_CUSTOMER_ACTION,
        RecoveryAction.EMAIL_FOR_NEW_CARD: RecoveryStatus.AWAITING_CUSTOMER_ACTION,
        RecoveryAction.ESCALATE_TO_SALES: RecoveryStatus.AWAITING_HUMAN_REVIEW,
        RecoveryAction.HALT_FOR_MANUAL_REVIEW: RecoveryStatus.AWAITING_HUMAN_REVIEW,
        RecoveryAction.HALT_AND_CHURN: RecoveryStatus.CLOSED_CHURNED,
    }[action]


_unmapped_status = set(RecoveryAction) - {
    RecoveryAction.SCHEDULE_MANDATE_RETRY,
    RecoveryAction.SILENT_RETRY,
    RecoveryAction.SEND_DISCOUNT,
    RecoveryAction.EMAIL_FOR_NEW_CARD,
    RecoveryAction.ESCALATE_TO_SALES,
    RecoveryAction.HALT_FOR_MANUAL_REVIEW,
    RecoveryAction.HALT_AND_CHURN,
}
if _unmapped_status:  # pragma: no cover - guards developer error
    raise RuntimeError(
        "_status_for is missing a status for: "
        + ", ".join(sorted(a.value for a in _unmapped_status))
    )


class RecoveryDecision(BaseModel):
    """The agent's adjudication of a single :class:`FailedTransaction`."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    transaction_id: str = Field(
        ...,
        min_length=3,
        max_length=64,
        description="Id of the FailedTransaction this decision applies to.",
    )
    action_taken: RecoveryAction = Field(
        ...,
        description="The single action selected from the allowed action set.",
    )
    rationale: str = Field(
        ...,
        min_length=10,
        max_length=1000,
        description=(
            "Human-auditable justification citing the signals that drove the "
            "action (decline type, days overdue, contact fatigue, LTV)."
        ),
    )
    status: Optional[RecoveryStatus] = Field(
        default=None,
        description=(
            "Where the account now stands. Derived from the action and retry "
            "schedule when omitted, and cross-checked when supplied, so the two "
            "can never contradict each other in the audit trail."
        ),
    )
    retry_schedule: Optional[RetrySchedule] = Field(
        default=None,
        description="The computed backoff window. Required for, and exclusive to, "
                    "SCHEDULE_MANDATE_RETRY.",
    )
    escalated_to_human: bool = Field(
        default=False,
        description="True when a human agent must review before execution.",
    )

    @model_validator(mode="before")
    @classmethod
    def _derive_status(cls, data: Any) -> Any:
        """Fill in ``status`` when the caller did not supply one.

        Derivation lives here rather than at every call site because a status
        that disagrees with its action is worse than no status at all -- it
        would make the audit trail assert two different things about the same
        row. Callers may still pass one explicitly; the after-validator then
        checks it agrees.
        """
        if not isinstance(data, dict) or data.get("status") is not None:
            return data
        try:
            action = RecoveryAction(data.get("action_taken"))
        except ValueError:
            return data  # let field validation report the bad action
        schedule = data.get("retry_schedule")
        strategy = None
        if isinstance(schedule, RetrySchedule):
            strategy = schedule.strategy
        elif isinstance(schedule, dict) and schedule.get("strategy") is not None:
            try:
                strategy = RetryStrategy(schedule["strategy"])
            except ValueError:
                strategy = None
        data["status"] = _status_for(action, strategy)
        return data

    @model_validator(mode="after")
    def _status_is_consistent_with_the_action(self) -> "RecoveryDecision":
        expected = _status_for(
            self.action_taken,
            self.retry_schedule.strategy if self.retry_schedule else None,
        )
        if self.status is not expected:
            raise ValueError(
                f"status={self.status.value if self.status else None} contradicts "
                f"action_taken={self.action_taken.value}"
                + (f" with strategy {self.retry_schedule.strategy.value}" if self.retry_schedule else "")
                + f"; expected {expected.value}"
            )
        return self

    @model_validator(mode="after")
    def _retry_schedule_belongs_only_to_a_scheduled_retry(self) -> "RecoveryDecision":
        """A backoff window is meaningless on an action that never retries.

        Enforced in both directions: a scheduled retry without a window would
        leave downstream automation with no date to act on, and a window on a
        churn or escalation would imply a retry that will never happen.
        """
        scheduling = self.action_taken is RecoveryAction.SCHEDULE_MANDATE_RETRY
        if scheduling and self.retry_schedule is None:
            raise ValueError("action_taken=schedule_mandate_retry requires a retry_schedule")
        if not scheduling and self.retry_schedule is not None:
            raise ValueError(
                f"retry_schedule is only valid for schedule_mandate_retry, "
                f"not {self.action_taken.value}"
            )
        return self

    @model_validator(mode="after")
    def _escalation_flag_matches_action(self) -> "RecoveryDecision":
        """Keep the flag and the action from contradicting each other.

        Downstream routing reads ``escalated_to_human`` to decide whether a
        case lands in a human queue; an ``ESCALATE_TO_SALES`` action with the
        flag unset would silently auto-execute a case the system explicitly
        handed to a person.
        """
        human_owned = {
            RecoveryAction.ESCALATE_TO_SALES,
            RecoveryAction.HALT_FOR_MANUAL_REVIEW,
        }
        if self.action_taken in human_owned and not self.escalated_to_human:
            raise ValueError(
                f"action_taken={self.action_taken.value} requires escalated_to_human=True"
            )
        return self


class LLMConfidence(str, Enum):
    """The model's self-reported confidence in its own proposal.

    Captured because a compliance reviewer auditing a discretionary decision
    needs to know not just what was chosen but how firmly. A ``LOW`` streak
    concentrated in one decline code is the signal that a rule is missing from
    the policy engine.
    """

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class LLMRecoveryProposal(BaseModel):
    """The LLM-facing projection of :class:`RecoveryDecision`.

    The model is asked for only the two fields it is actually qualified to
    produce. ``transaction_id`` is filled in by the agent from the record it
    dispatched -- never by the model, which would let a hallucinated id
    misroute a real action -- and ``escalated_to_human`` is always ``False``
    on this path because escalation is a policy-owned outcome.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    action: LLMAction = Field(
        ...,
        description=(
            "silent_retry: re-present the card now without contacting the "
            "customer. send_discount: offer a one-time discount to convert a "
            "price-sensitive or churn-risk account. schedule_mandate_retry: "
            "hand the mandate to the retry sequencer, which computes a backoff "
            "window from the decline's root cause (payday boundary, issuer "
            "cooling period, or authentication window)."
        ),
    )
    rationale: str = Field(
        ...,
        min_length=10,
        max_length=600,
        description=(
            "One or two sentences citing the specific signals that drove the "
            "action: decline code, days overdue, contact attempts, and LTV."
        ),
    )
    confidence: LLMConfidence = Field(
        ...,
        description=(
            "How firmly the signals support this action. 'high': the signals "
            "point one way with no material counter-argument. 'medium': a "
            "defensible call with a real alternative. 'low': the signals are "
            "thin or conflicting and a reviewer should look at this row."
        ),
    )
