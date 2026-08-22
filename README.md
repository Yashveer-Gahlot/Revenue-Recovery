# AI Revenue Recovery

An agentic system for recovering failed subscription payments. A deterministic
policy engine decides what it can; an LLM decides only what is left; every
decision lands in a tamper-evident audit trail.

**This agent implements:**

1. **Failed-Subscription Recovery** — adjudicates every failed charge to a
   closed set of recovery actions, executes them, and reports the outcome.
2. **Root Cause Analysis** — classifies every decline on a second axis
   (`decline_root_cause`: `ISSUER_DOWNTIME`, `INSUFFICIENT_BALANCE`,
   `MANDATE_EXPIRED`, `USER_AUTHENTICATION_FAILED`, …), logged on every
   transaction and promoted to its own block in the audit record.
3. **Mandate Retry Sequencing** — `SCHEDULE_MANDATE_RETRY` hands the mandate to
   a sequencer that computes the backoff window *from the root cause*: an
   immediate re-presentment for a gateway glitch, a cooling period for an
   issuer limit, or the next payday boundary at 09:00 for an empty balance.

Plus a **Promise-to-Pay** state: where outreach secured a future payment date,
the account is held at `PROMISE_TO_PAY_PENDING` and dunning is suspended until
that date passes.

**The design claim:** the interesting problem in agentic payments is not
getting a model to choose an action — it is *bounding what the model is allowed
to choose at all*. Here the LLM cannot churn a customer, escalate to a human,
or declare a card dead, because those strings are absent from the JSON schema it
decodes against. On the bundled 100-row fixture, **59% of the queue never
reaches the model**.

```bash
pip install -r requirements.txt
python3 demo.py          # live batch + executive ROI scorecard
python3 -m pytest tests/ -q   # 342 tests
```

---

## Contents

| File | Role |
| --- | --- |
| `models.py` | Pydantic schemas, decline + root-cause taxonomies, action/status vocabularies. |
| `agent.py` | `PolicyEngine` guardrails, `MandateRetrySequencer`, the LLM tier, mocked execution. |
| `audit.py` | Append-only, hash-chained JSONL audit trail. |
| `batch_runner.py` | Concurrent batch driver; audits every row exactly once. |
| `evaluator.py` | ROI dashboard computed from the audit log. |
| `demo.py` | Live-updating CLI demo + executive scorecard. |
| `data_generator.py` | Reproducible 100-row `failed_payments.csv`. |
| `generate_stress_data.py` | 25-row adversarial corpus + expected-disposition manifest. |
| `tests/` | 342 tests across five suites. |

---

## System architecture

```mermaid
flowchart TD
    CSV[failed_payments.csv] --> IN{{"Ingest<br/>Pydantic validation"}}
    IN -->|malformed| EX[["ingest_failure<br/>logged, run continues"]]
    IN -->|valid| PE

    subgraph PE ["PolicyEngine — deterministic, no network, first match wins"]
        direction TB
        R0{"decline code<br/>not in taxonomy?"} -->|yes| A0[halt_for_manual_review]
        R0 -->|no| R1{"hard decline?"}
        R1 -->|yes| A1[email_for_new_card]
        R1 -->|no| RP{"live promise<br/>to pay?"}
        RP -->|yes| AP["schedule_mandate_retry<br/>on the promised date<br/>PROMISE_TO_PAY_PENDING"]
        RP -->|no| R2{"contact_attempts >= 3?"}
        R2 -->|yes| A2[halt_and_churn]
        R2 -->|no| R3{"overdue > 14d<br/>AND LTV > $500?"}
        R3 -->|yes| A3[escalate_to_sales]
    end

    R3 -->|no rule fired| LLM
    LLM["Claude — messages.parse<br/>schema admits exactly 3 actions"] -->|ok| A4["silent_retry<br/>send_discount<br/>schedule_mandate_retry"]
    A4 --> SEQ{{"MandateRetrySequencer<br/>window from root cause"}}
    LLM -->|"timeout / 429 / 5xx<br/>refusal / malformed"| FB["halt_for_manual_review<br/>marked degraded"]

    A0 & A1 & A2 & A3 & AP & SEQ & FB --> DEC[RecoveryDecision]
    DEC --> AUD[("Audit trail<br/>hash-chained JSONL")]
    AUD --> EXEC["execute() — mocked side effects"]
    AUD --> ROI["evaluator.py — ROI dashboard"]
    EX --> AUD
```

<details>
<summary>ASCII equivalent</summary>

```
  failed_payments.csv
          |
          v
  +----------------+  malformed   +--------------------------------+
  |    Ingest      |------------->| ingest_failure (run continues) |
  | (Pydantic)     |              +--------------------------------+
  +----------------+                              |
          | valid                                 |
          v                                       |
  +==========================================+    |
  |  PolicyEngine  (ordered, first match)    |    |
  |                                          |    |
  |  0. unknown code?  -> halt_for_manual_review   |
  |  1. hard decline?  -> email_for_new_card  |    |
  |  2. live promise?  -> schedule_mandate_retry   |
  |                       (PROMISE_TO_PAY_PENDING) |
  |  3. attempts >= 3? -> halt_and_churn      |    |
  |  4. >14d AND >$500 -> escalate_to_sales   |    |
  +==========================================+    |
          | nothing fired                         |
          v                                       |
  +------------------------------------------+    |
  |  Claude  (messages.parse)                |    |
  |  schema = {silent_retry, send_discount,  |    |
  |    schedule_mandate_retry} <- only these |    |
  +------------------------------------------+    |
          |                                       |
          v                                       |
  +------------------------------------------+    |
  |  MandateRetrySequencer                   |    |
  |  root cause -> backoff window            |    |
  +------------------------------------------+    |
          |                    | failure          |
          |                    v                  |
          |    halt_for_manual_review (degraded)  |
          v                    |                  |
      RecoveryDecision <-------+                  |
          |                                       |
          v                                       |
  +----------------------------+ <----------------+
  |  Audit trail (JSONL)       |
  |  prev_hash -> record_hash  |
  +----------------------------+
          |                \
          v                 v
     execute()         evaluator.py
   (mocked I/O)        (ROI report)
```
</details>

### Two tiers of authority

| Tier | Actions | Who decides |
| --- | --- | --- |
| **Policy-owned** | `email_for_new_card`, `halt_and_churn`, `escalate_to_sales`, `halt_for_manual_review` | Deterministic code only. Terminal, costly, or commits a human. |
| **Model-owned** | `silent_retry`, `send_discount`, `schedule_mandate_retry` | The LLM, within the guardrails. Reversible, low blast radius. |

The separation is **structural, not instructional**. `LLMRecoveryProposal.action`
is an enum of exactly three values, and that enum is what becomes the JSON
schema on the wire:

```
request output_config.format.schema.$defs.LLMAction.enum
  = ["schedule_mandate_retry", "send_discount", "silent_retry"]
```

A prompt saying "don't churn customers" is a suggestion. A schema without
`halt_and_churn` in it is a guarantee. The model also never supplies
`transaction_id` — the agent fills it from the dispatched record, so a
hallucinated id cannot misroute a real side effect — and it never supplies a
retry *date*: it picks `schedule_mandate_retry`, and the sequencer computes the
window. Dates are arithmetic, and a wrong one silently re-presents at the worst
possible moment.

---

## The policy guardrails

Rules are a declarative ordered tuple, not an `if`/`elif` chain, so precedence
is inspectable, each rule is unit-testable alone, the firing rule's name lands
in the audit record, and thresholds live in one `PolicyThresholds` object that
can be tuned per segment without touching rule logic.

| # | Rule | Condition | Action | Why it runs before the LLM |
| --- | --- | --- | --- | --- |
| 0 | `unknown_decline_quarantine` | code absent from the taxonomy | `halt_for_manual_review` | Guessing soft retries a possibly stolen card; guessing hard tells a customer with a good card that it is dead. |
| 1 | `hard_decline_terminal` | decline type is HARD | `email_for_new_card` | The taxonomy *guarantees* a retry fails. Paying a model to re-derive that is waste. |
| 2 | `promise_to_pay_outstanding` | `promised_payment_date >= today` | `schedule_mandate_retry` on that date, status `PROMISE_TO_PAY_PENDING` | Dunning a customer who already agreed to pay breaks the agreement the outreach just bought — the most avoidable way to turn a recoverable account into a complaint. |
| 3 | `contact_fatigue_exhausted` | `contact_attempts >= 3` | `halt_and_churn` | Further outreach damages the relationship and risks spam classification. |
| 4 | `high_value_aged_receivable` | `days_overdue > 14` **and** `customer_ltv > 500` | `escalate_to_sales` | Automated dunning has had its window; a human recovers more value than another retry. |

Four reasons the guardrails come first rather than filtering the model's output:

* **Cost** — 57% of a real dunning queue is settled by three rules.
* **Safety** — terminal actions must be decided by code that shows up in a diff.
* **Availability** — the queue keeps draining when the API is down; only the
  discretionary tier degrades.
* **Auditability** — *"why did you stop contacting me?"* answers with a rule
  name and a threshold, not generated prose.

### Documented trade-offs

**A promise outranks fatigue and escalation, but not a dead card.** An account
that promised to pay is not churned for contact fatigue and does not page sales
— but if the card itself is a hard decline, `email_for_new_card` still wins,
because re-presenting a stolen card on the promised date would simply fail. A
promise dated *in the past* is a broken promise: it does not hold dunning, and
normal adjudication resumes.

**Rule 3 precedes rule 4.** An aged, high-value account already contacted three
times is churned rather than escalated. That is a real business decision, not an
accident; reordering the tuple flips it, and `test_rule_order_is_swappable`
demonstrates the swap so the choice stays visible.

**Boundaries are strict and pinned.** `contact_attempts == 2` passes and `== 3`
stops; `days_overdue == 14` and `customer_ltv == 500.00` both fail to escalate.
The whole 0–5 attempt curve is asserted, so an off-by-one anywhere fails a test.

### Degraded mode

Any API timeout, rate limit, 5xx, refusal, malformed response, or unexpected
client bug degrades that row to **`halt_for_manual_review`** and marks it
`fallback`. A degraded row has had *no* judgement applied to it; guessing an
action — even a mild one — would put an unreviewed decision into the same audit
trail as reviewed ones. The batch always completes.

---

## Root cause analysis

Recoverability (`decline_type`) and root cause (`decline_root_cause`) are
orthogonal, and both are needed: recoverability decides *whether* to retry, the
root cause decides *when*. An issuer outage clears in minutes, an empty balance
clears on payday, and an expired mandate never clears without customer action.

Every decline code maps to exactly one root cause, enforced at import — a new
code cannot be added without classifying it on both axes.

| Root cause | From codes | Retry window |
| --- | --- | --- |
| `PROCESSING_ERROR` | `processing_error` | immediate — our side glitched |
| `ISSUER_DOWNTIME` | `issuer_not_available`, `try_again_later` | 6h cooling period |
| `ISSUER_POLICY_DECLINE` | `do_not_honor` | 24h cooling period |
| `VELOCITY_LIMIT_EXCEEDED` | `card_velocity_exceeded`, `withdrawal_count_limit_exceeded` | 24h — limits reset daily |
| `INSUFFICIENT_BALANCE` | `insufficient_funds` | next payday boundary, 09:00 UTC |
| `USER_AUTHENTICATION_FAILED` | `authentication_required` | 48h authentication window |
| `MANDATE_EXPIRED` | `expired_card` | **no retry** — needs a new mandate |
| `MANDATE_REVOKED` | `revoked_authorization` | **no retry** |
| `CREDENTIAL_COMPROMISED` | `stolen_card`, `lost_card`, `pickup_card`, `fraudulent` | **no retry** |
| `ACCOUNT_CLOSED` | `invalid_account` | **no retry** |
| `UNKNOWN` | unrecognised gateway codes | **no retry** — quarantined for a human |

## Mandate retry sequencing

`SCHEDULE_MANDATE_RETRY` never carries a date chosen by the model. The model
picks the action; `MandateRetrySequencer` computes the window:

```python
schedule = MandateRetrySequencer().sequence(transaction, as_of)
# RetrySchedule(strategy=POST_SALARY_WINDOW,
#               computed_at=2026-08-22T14:30Z,
#               scheduled_for=2026-09-01T09:00Z,   # next payday, 09:00
#               attempt_number=2, backoff_hours=234.5,
#               basis="Balance was short, so the account needs funding …")
```

Every schedule records the reference instant it was computed from, so an
auditor can re-derive the backoff without knowing when the batch ran. A batch
resolves `as_of` **once** and shares it, so a long run cannot drift across a day
boundary mid-flight. Morning re-presentment (09:00) on date-aligned windows
gives a same-day retry room before the account is spent again.

The model's schema contains no date field at all, and `RecoveryDecision`
enforces the pairing in both directions: `schedule_mandate_retry` without a
window is rejected, and a window attached to `halt_and_churn` is rejected.

## Promise-to-pay

When prior outreach secured a payment date, the input carries
`promised_payment_date` and the policy engine holds the account:

| Promise | Behaviour |
| --- | --- |
| Dated in the future | `PROMISE_TO_PAY_PENDING`; retry scheduled for that date at 09:00; **no LLM call, no outreach, no churn** |
| Dated today | Still live — the customer has until the end of the day they named |
| Dated in the past | Broken promise; does not hold dunning, normal adjudication resumes |
| Absent | Business as usual |

`RecoveryStatus` answers a different question from the action: two accounts can
both get `schedule_mandate_retry` while one waits on a payday window
(`RETRY_SCHEDULED`) and the other on a date the customer personally committed to
(`PROMISE_TO_PAY_PENDING`). The status is derived from the action and strategy
rather than set by hand, and cross-checked when supplied, so the audit trail can
never assert two different things about one row.

## Benchmark results

Fixture: `data/failed_payments.csv`, 100 synthetic failed charges, 70% soft /
30% hard declines. Offline decision tier (deterministic stub), so the numbers
are reproducible without an API key.

### Recovery rate — projected, not measured

| Metric | Value |
| --- | --- |
| Total revenue at risk | **$13,836.69** across 100 charges |
| Projected recovery | **$1,082.30** |
| Recovery rate | **7.8%** of revenue at risk |
| Gross under the model | $3,855.75 (27.9% of exposure) |
| Gross *excluded* from the model | $9,980.94 |
| Written off on purpose | $2,969.35 (`halt_and_churn`) |

Per-action, with assumed rates applied only where one was supplied:

| Action | Txns | Gross at risk | Assumed rate | Projected |
| --- | ---: | ---: | ---: | ---: |
| `schedule_mandate_retry` | 44 | $6,863.59 | unmodelled | $0.00 |
| `email_for_new_card` | 30 | $3,077.87 | 20% | $615.57 |
| `halt_and_churn` | 21 | $2,969.35 | written off | $0.00 |
| `silent_retry` | 3 | $777.88 | 60% | $466.73 |
| `send_discount` | 1 | $99.00 | unmodelled | $0.00 |
| `escalate_to_sales` | 1 | $49.00 | unmodelled | $0.00 |

> **The 7.8% is deliberately unflattering.** `schedule_mandate_retry` — the
> largest bucket at $6,863.59 — carries no success-rate assumption and
> contributes zero, even though it is the action with a *computed* retry date
> attached and therefore the one most likely to convert. Four of six actions are
> unmodelled, so **$9,980.94 of exposure is excluded rather than estimated**,
> and the figure is a floor over a subset, not a forecast. Inventing a rate for
> the scheduled-retry bucket would roughly triple the headline and make the
> whole report unfalsifiable.

> **"Projected", never "measured".** The rates are planning assumptions applied
> to actions taken. The execution layer is mocked — not one charge has been
> re-presented to an issuer, and no settlement data exists. The report keeps a
> `Measured` column reading `no data` so the distinction survives a screenshot.
> When real outcomes arrive they fill that column, and model can finally be
> compared against reality.

### False-positive prevention: what it saves and what it costs

The stopping rules prevented **59 automated actions holding $7,439.22**. Those
blocks are not all equal, and the report splits them:

| Rule | Blocked | Value held | Basis | Prevented |
| --- | ---: | ---: | --- | --- |
| `hard_decline_terminal` | 30 | $3,077.87 | **provable** | retry of a permanently dead credential |
| `contact_fatigue_exhausted` | 21 | $2,969.35 | policy choice | a 4th+ contact to a non-responder |
| `promise_to_pay_outstanding` | 7 | $1,343.00 | policy choice | dunning an account that already agreed to pay |
| `high_value_aged_receivable` | 1 | $49.00 | policy choice | an automated touch on a high-value account |

**The saving.** 30 blocks are *provably* futile retries — the decline taxonomy
guarantees they fail. Each avoided retry saves an interchange fee and a step
toward card-network excessive-retry penalties. This is the only category that
can be called a demonstrable win.

**The cost.** Prevention is not free. `halt_and_churn` **abandons $2,969.35** it
might have recovered with more outreach, and 29 of the 59 blocks encode business
preference whose correctness this data cannot prove. Presenting all 57 as
"prevented false positives" would be the overclaim a reviewer probes first, so
the dashboard labels them `policy choice` and the write-off is counted as
revenue at risk, never as recovery.

**The compute saving is unambiguous:** 59 of 100 rows never reached the API.
Token telemetry is unavailable in offline runs, so no dollar figure for avoided
API spend is asserted.

### Root cause and status distribution

Every row is classified on both axes and lands in one recovery state:

| Root cause | Rows | | Recovery status | Rows |
| --- | ---: | --- | --- | ---: |
| `INSUFFICIENT_BALANCE` | 34 | | `RETRY_SCHEDULED` | 37 |
| `MANDATE_EXPIRED` | 13 | | `AWAITING_CUSTOMER_ACTION` | 31 |
| `CREDENTIAL_COMPROMISED` | 12 | | `CLOSED_CHURNED` | 21 |
| `ISSUER_POLICY_DECLINE` | 11 | | `PROMISE_TO_PAY_PENDING` | 7 |
| `PROCESSING_ERROR` | 9 | | `RETRY_IN_FLIGHT` | 3 |
| `VELOCITY_LIMIT_EXCEEDED` | 6 | | `AWAITING_HUMAN_REVIEW` | 1 |
| `ISSUER_DOWNTIME` | 6 | | | |
| `ACCOUNT_CLOSED` | 5 | | | |
| `USER_AUTHENTICATION_FAILED` | 4 | | | |

Retry windows computed by the sequencer: 17 cooling period, 11 post-salary,
7 customer-promised date, 6 immediate, 3 post-authentication.

### Adversarial corpus

`data/stress_test.csv` — 25 hostile rows, each declaring an expected
disposition the suite asserts against in both ingestion modes:

| Disposition | Rows | Meaning |
| --- | ---: | --- |
| `rejected` | 15 | Must fail validation, logged as `ingest_failure` |
| `quarantined` | 4 | Parses under `--lenient`, then halts for manual review |
| `normalised` | 3 | A known code in disguise; resolved, then adjudicated |
| `adjudicated` | 3 | Hostile but valid — must be processed, not dropped |

Covering `$0.00`, `-$50.00`, `NaN`, `Infinity`, `1E999`, `$49.00`, `1,299.00`,
missing fields, blank/unknown codes (`fraud_suspected_v2`, `bank_maintenance`,
`regulatory_hold`), other processors' spellings (`card_expired`,
`account_closed`), $100,000 LTV, 365 days overdue, and a spreadsheet-formula
injection id. The strongest assertion: **no row dispositioned `rejected` or
`quarantined` ever produces a retry action.**

### Test suite

```
 Suite / test class                       Covers                           Tests   Pass   Fail
 ────────────────────────────────────────────────────────────────────────────────────────────
 tests/test_agent.py                      policy engine & LLM tier            53     53      0
 tests/test_audit.py                      audit trail & tamper evidence       18     18      0
 tests/test_batch_runner.py               batch accounting & failures         12     12      0
 tests/test_evaluator.py                  ROI metric arithmetic               24     24      0
 tests/test_suite.py                      guardrails, corpus, resilience     235    235      0
 ────────────────────────────────────────────────────────────────────────────────────────────
 TOTAL                                                                       342    342      0
```

---

## Audit trail schema

One append-only JSONL record per transaction. `processed + ingest_failures ==
total_rows` is asserted by the suite, so the log always accounts for every input
row.

```jsonc
{
  "schema_version": 1,
  "sequence": 1,                       // contiguous; a gap breaks verification
  "record_id": "aud_d033f844...",
  "run_id": "run_d50fa1eb5b18",
  "logged_at": "2026-08-20T20:52:09.467Z",   // always UTC
  "prev_hash": "0000…0000",            // chain link to the previous record
  "event": "decision",                 // | "ingest_failure" | "run_summary"
  "row_number": 9,                     // recovers input order
  "transaction_id": "txn_a53fabf3e3fc",

  "input": {                           // the validated row, verbatim
    "id": "txn_a53fabf3e3fc",
    "amount": "19.00",                 // Decimal as string — never float
    "decline_code": "try_again_later",
    "raw_decline_code": null,          // gateway's original, if it differed
    "promised_payment_date": null,     // set when outreach secured a date
    "days_overdue": 7,
    "contact_attempts": 1,
    "customer_ltv": "239.04",
    "decline_type": "soft",                    // derived
    "decline_root_cause": "ISSUER_DOWNTIME",   // derived
    "is_retryable": true                       // derived
  },

  "root_cause_analysis": {             // (2) promoted to its own block
    "decline_code": "try_again_later",
    "raw_decline_code": null,
    "decline_type": "soft",
    "decline_root_cause": "ISSUER_DOWNTIME",
    "is_retryable": true
  },

  "retry_sequencing": {                // (3) the computed backoff window
    "scheduled": true,
    "strategy": "COOLING_PERIOD",      // or POST_SALARY_WINDOW, IMMEDIATE,
                                       // POST_AUTHENTICATION_WINDOW,
                                       // CUSTOMER_PROMISED_DATE
    "computed_at": "2026-08-22T14:30:00+00:00",
    "scheduled_for": "2026-08-22T20:30:00+00:00",
    "backoff_hours": 6.0,
    "attempt_number": 2,
    "basis": "Issuer was unreachable. Outages typically clear within hours …"
  },                                   // {"scheduled": false} when none

  "recovery_status": "RETRY_SCHEDULED",  // PROMISE_TO_PAY_PENDING when a
                                         // customer promise is outstanding

  "policy": {
    "rule_fired": null,                // or the rule's name
    "bypassed_llm": false,
    "configuration": {                 // thresholds IN FORCE at decision time
      "rules_in_order": ["unknown_decline_quarantine", "hard_decline_terminal",
                         "contact_fatigue_exhausted", "high_value_aged_receivable"],
      "thresholds": {"max_contact_attempts": 3, "aging_days": 14,
                     "high_value_ltv": "500"}
    }
  },

  "llm": {
    "invoked": true,
    "model": "claude-opus-5",
    "raw_json_output": "{\"action\":\"delay_retry\",\"rationale\":\"…\",\"confidence\":\"medium\"}",
    "parsed_output": {"action": "delay_retry", "rationale": "…", "confidence": "medium"},
    "usage": {"input_tokens": 412, "output_tokens": 63},
    "latency_ms": 1840.2,
    "request_id": "req_018Ee…"
    // when not invoked: "skip_reason", and "error" on a degraded row
  },

  "decision_source": "llm",            // policy | llm | fallback
  "chosen_action": "schedule_mandate_retry",
  "escalated_to_human": false,
  "decision": { "transaction_id": "…", "action_taken": "schedule_mandate_retry",
                "status": "RETRY_SCHEDULED", "retry_schedule": { … },
                "rationale": "[llm] …", "escalated_to_human": false },

  "confidence_rationale": "MEDIUM (model self-reported). …",
  "record_hash": "463798c9…"           // SHA-256 over the canonical JSON above
}
```

**Why JSONL and not SQLite.** The record is a nested document, the access
pattern is append-then-read-sequentially, and a single-writer append-only text
file has a far smaller corruption surface under a crash than a B-tree. A SQLite
mirror is reasonable for indexed querying later; it is not where the immutable
record should live.

**`raw_json_output` is the model's exact emitted text**, retained pre-parse.
Parsing destroys the original artefact, and an audit trail must keep it.

**`root_cause_analysis` and `retry_sequencing` are their own blocks**, not left
implicit in the input dump. "Why did this fail?" and "when will we try again?"
are questions reviewers ask directly and should not have to derive. The
`policy.configuration` block likewise records the sequencer's tuning — salary
days, retry hour, and every cooling window — alongside the thresholds, so a
record can state the full configuration it was decided under.

**`confidence_rationale` is worded per tier**, because the basis genuinely
differs — flattening them into one reassuring sentence would be the dishonest
option:

* `CERTAIN (deterministic).` — cites the arithmetic: *"contact_attempts=4 met or
  exceeded the fatigue ceiling of 3. No model was consulted."*
* `HIGH|MEDIUM|LOW (model self-reported).` — the model's calibrated confidence,
  the schema it was constrained to, the guardrails it cleared, its stated basis.
* `NONE (degraded).` — *"No model judgement was available (API error 529). …
  must be re-adjudicated."*

### Tamper evidence

Each record commits to its predecessor. Editing, deleting, or reordering any
record breaks every hash after it:

```
before: chain intact: 11 records verified
edit seq=2, halt_and_churn -> silent_retry
after : CHAIN BROKEN at sequence 2: record_hash does not match content
forger recomputes that hash -> CHAIN BROKEN at sequence 3: prev_hash does not match
```

Forging one record requires rewriting every record after it. This does not
replace filesystem permissions or WORM storage — it is the layer that tells you
those failed. `evaluator.py` verifies the chain *before* printing any figure and
refuses to report on a broken log.

Durability is deliberately expensive: every record is `fsync`-ed before `log()`
returns, and a failure to *write* an audit record aborts the batch. Acting on a
decision that could not be recorded is the one failure a compliance system must
not tolerate.

---

## One-command setup

```bash
pip install -r requirements.txt
```

Python 3.11+. No API key needed — everything below runs offline against a
deterministic stub decision tier.

### Run the demo

```bash
python3 demo.py
```

Live-updating table with four status badges, then the executive ROI scorecard.

| Badge | Meaning |
| --- | --- |
| `[LLM RECOVERED]` | the model chose a recovery action — rows *routed to* recovery, not money collected |
| `[POLICY BLOCKED]` | a stopping rule settled it; no LLM call was made |
| `[ESCALATED]` | handed to a person on purpose |
| `[FAILED/EXCEPTION]` | unparseable, or decided with no model judgement |

```bash
python3 demo.py --input data/stress_test.csv   # all four badges
python3 demo.py --delay 0                      # skip presentation pacing
python3 demo.py --width 104 --export-svg demo.svg
python3 demo.py --live                         # real Claude API (needs credentials)
```

### Run the tests

```bash
python3 -m pytest tests/ -q                # 342 tests
python3 -m pytest tests/test_suite.py -q   # guardrails, corpus, resilience
```

### The rest of the pipeline

```bash
python3 data_generator.py                    # regenerate failed_payments.csv
python3 generate_stress_data.py              # regenerate the adversarial corpus
python3 batch_runner.py --offline --lenient  # batch + audit trail
python3 evaluator.py                         # ROI dashboard
python3 evaluator.py --export-svg report.svg # scalable artifact
python3 audit.py audit/recovery_audit.jsonl  # verify the hash chain
```

### Going live

Set `ANTHROPIC_API_KEY` (or run `ant auth login`) and drop `--offline` /
add `--live`. The model is `claude-opus-5` at `effort: low`, appropriate for
per-transaction triage. Policy-resolved rows never construct an API client, so a
queue settled entirely by guardrails needs no credentials at all.

### Ingestion modes

Regenerating `failed_payments.csv` refreshes its `promised_payment_date` values
relative to the day you run it, so a freshly generated fixture always has live
promises. Running a months-old fixture is not a failure — those promises simply
read as broken, and the pipeline handles that path explicitly.

`--lenient` normalises decline codes (case, whitespace, known gateway synonyms)
and quarantines unrecognised ones as `unknown_decline`, which the policy engine
halts for manual review. Without it an unknown code is an ingest failure and the
row is never adjudicated. Lenient is the better default in production — the
row's money enters revenue-at-risk instead of vanishing into an exception queue,
with the same human-review outcome — but it stays opt-in so the choice is
explicit.
