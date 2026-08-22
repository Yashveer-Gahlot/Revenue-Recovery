# AI Revenue Recovery

An agentic system for recovering failed subscription payments. A deterministic
policy engine decides what it can; an LLM decides only what is left; every
decision lands in a tamper-evident audit trail.

**The design claim:** the interesting problem in agentic payments is not
getting a model to choose an action — it is *bounding what the model is allowed
to choose at all*. Here the LLM cannot churn a customer, escalate to a human,
or declare a card dead, because those strings are absent from the JSON schema it
decodes against. On the bundled 100-row fixture, **57% of the queue never
reaches the model**.

```bash
pip install -r requirements.txt
python3 demo.py          # live batch + executive ROI scorecard
python3 -m pytest tests/ -q   # 286 tests
```

---

## Contents

| File | Role |
| --- | --- |
| `models.py` | Pydantic schemas, decline taxonomy, the closed action vocabulary. |
| `agent.py` | `PolicyEngine` guardrails, the LLM tier, mocked execution layer. |
| `audit.py` | Append-only, hash-chained JSONL audit trail. |
| `batch_runner.py` | Concurrent batch driver; audits every row exactly once. |
| `evaluator.py` | ROI dashboard computed from the audit log. |
| `demo.py` | Live-updating CLI demo + executive scorecard. |
| `data_generator.py` | Reproducible 100-row `failed_payments.csv`. |
| `generate_stress_data.py` | 25-row adversarial corpus + expected-disposition manifest. |
| `tests/` | 286 tests across five suites. |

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
        R1 -->|no| R2{"contact_attempts >= 3?"}
        R2 -->|yes| A2[halt_and_churn]
        R2 -->|no| R3{"overdue > 14d<br/>AND LTV > $500?"}
        R3 -->|yes| A3[escalate_to_sales]
    end

    R3 -->|no rule fired| LLM
    LLM["Claude — messages.parse<br/>schema admits exactly 3 actions"] -->|ok| A4["silent_retry<br/>send_discount<br/>delay_retry"]
    LLM -->|"timeout / 429 / 5xx<br/>refusal / malformed"| FB["halt_for_manual_review<br/>marked degraded"]

    A0 & A1 & A2 & A3 & A4 & FB --> DEC[RecoveryDecision]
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
  |  2. attempts >= 3? -> halt_and_churn      |    |
  |  3. >14d AND >$500 -> escalate_to_sales   |    |
  +==========================================+    |
          | nothing fired                         |
          v                                       |
  +------------------------------------------+    |
  |  Claude  (messages.parse)                |    |
  |  schema = {silent_retry, send_discount,  |    |
  |            delay_retry}  <- only these   |    |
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
| **Model-owned** | `silent_retry`, `send_discount`, `delay_retry` | The LLM, within the guardrails. Reversible, low blast radius. |

The separation is **structural, not instructional**. `LLMRecoveryProposal.action`
is an enum of exactly three values, and that enum is what becomes the JSON
schema on the wire:

```
request output_config.format.schema.$defs.LLMAction.enum
  = ["delay_retry", "send_discount", "silent_retry"]
```

A prompt saying "don't churn customers" is a suggestion. A schema without
`halt_and_churn` in it is a guarantee. The model also never supplies
`transaction_id` — the agent fills it from the dispatched record, so a
hallucinated id cannot misroute a real side effect.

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
| 2 | `contact_fatigue_exhausted` | `contact_attempts >= 3` | `halt_and_churn` | Further outreach damages the relationship and risks spam classification. |
| 3 | `high_value_aged_receivable` | `days_overdue > 14` **and** `customer_ltv > 500` | `escalate_to_sales` | Automated dunning has had its window; a human recovers more value than another retry. |

Four reasons the guardrails come first rather than filtering the model's output:

* **Cost** — 57% of a real dunning queue is settled by three rules.
* **Safety** — terminal actions must be decided by code that shows up in a diff.
* **Availability** — the queue keeps draining when the API is down; only the
  discretionary tier degrades.
* **Auditability** — *"why did you stop contacting me?"* answers with a rule
  name and a threshold, not generated prose.

### Documented trade-offs

**Rule 2 precedes rule 3.** An aged, high-value account already contacted three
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

## Benchmark results

Fixture: `data/failed_payments.csv`, 100 synthetic failed charges, 70% soft /
30% hard declines. Offline decision tier (deterministic stub), so the numbers
are reproducible without an API key.

### Recovery rate — projected, not measured

| Metric | Value |
| --- | --- |
| Total revenue at risk | **$17,773.93** across 100 charges |
| Projected recovery | **$718.41** |
| Recovery rate | **4.0%** of revenue at risk |
| Gross under the model | $3,378.11 (19% of exposure) |
| Gross *excluded* from the model | $14,395.82 |
| Written off on purpose | $3,890.05 (`halt_and_churn`) |

Per-action, with assumed rates applied only where one was supplied:

| Action | Txns | Gross at risk | Assumed rate | Projected |
| --- | ---: | ---: | ---: | ---: |
| `delay_retry` | 38 | $7,298.63 | unmodelled | $0.00 |
| `halt_and_churn` | 22 | $3,890.05 | written off | $0.00 |
| `email_for_new_card` | 30 | $3,271.12 | 20% | $654.22 |
| `escalate_to_sales` | 5 | $1,855.66 | unmodelled | $0.00 |
| `send_discount` | 1 | $1,351.48 | unmodelled | $0.00 |
| `silent_retry` | 4 | $106.99 | 60% | $64.19 |

> **The 4.0% is deliberately unflattering.** `delay_retry` — the largest bucket
> at $7,298.63 — carries no success-rate assumption and contributes zero. Four
> of six actions are unmodelled, so **$14,395.82 of exposure is excluded rather
> than estimated**, and the figure is a floor over a subset, not a forecast.
> Inventing a rate for `delay_retry` would roughly triple the headline and make
> the whole report unfalsifiable.

> **"Projected", never "measured".** The rates are planning assumptions applied
> to actions taken. The execution layer is mocked — not one charge has been
> re-presented to an issuer, and no settlement data exists. The report keeps a
> `Measured` column reading `no data` so the distinction survives a screenshot.
> When real outcomes arrive they fill that column, and model can finally be
> compared against reality.

### False-positive prevention: what it saves and what it costs

The stopping rules prevented **57 automated actions holding $9,016.83**. Those
blocks are not all equal, and the report splits them:

| Rule | Blocked | Value held | Basis | Prevented |
| --- | ---: | ---: | --- | --- |
| `hard_decline_terminal` | 30 | $3,271.12 | **provable** | retry of a permanently dead credential |
| `contact_fatigue_exhausted` | 22 | $3,890.05 | policy choice | a 4th+ contact to a non-responder |
| `high_value_aged_receivable` | 5 | $1,855.66 | policy choice | an automated touch on a high-value account |

**The saving.** 30 blocks are *provably* futile retries — the decline taxonomy
guarantees they fail. Each avoided retry saves an interchange fee and a step
toward card-network excessive-retry penalties. This is the only category that
can be called a demonstrable win.

**The cost.** Prevention is not free. `halt_and_churn` **abandons $3,890.05** it
might have recovered with more outreach, and 27 of the 57 blocks encode business
preference whose correctness this data cannot prove. Presenting all 57 as
"prevented false positives" would be the overclaim a reviewer probes first, so
the dashboard labels them `policy choice` and the write-off is counted as
revenue at risk, never as recovery.

**The compute saving is unambiguous:** 57 of 100 rows never reached the API.
Token telemetry is unavailable in offline runs, so no dollar figure for avoided
API spend is asserted.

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
 tests/test_suite.py                      guardrails, corpus, resilience     179    179      0
 ────────────────────────────────────────────────────────────────────────────────────────────
 TOTAL                                                                       286    286      0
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
    "days_overdue": 7,
    "contact_attempts": 1,
    "customer_ltv": "239.04",
    "decline_type": "soft",            // derived
    "is_retryable": true               // derived
  },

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
  "chosen_action": "delay_retry",
  "escalated_to_human": false,
  "decision": { "transaction_id": "…", "action_taken": "delay_retry",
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
python3 -m pytest tests/ -q                # 286 tests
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

`--lenient` normalises decline codes (case, whitespace, known gateway synonyms)
and quarantines unrecognised ones as `unknown_decline`, which the policy engine
halts for manual review. Without it an unknown code is an ingest failure and the
row is never adjudicated. Lenient is the better default in production — the
row's money enters revenue-at-risk instead of vanishing into an exception queue,
with the same human-review outcome — but it stays opt-in so the choice is
explicit.



