# Revenue Recovery

AI-driven recovery of failed subscription payments: ingest failed charges, decide
the cheapest next action that recovers the revenue, and escalate the cases a
human should own.

## Architecture

| Module | Responsibility |
| --- | --- |
| `models.py` | Domain schemas (Pydantic v2) and the authoritative decline taxonomy. |
| `data_generator.py` | Reproducible synthetic `failed_payments.csv` fixtures. |
| `agent.py` | `PolicyEngine` guardrails, the LLM tier, and the (mocked) execution layer. |
| `audit.py` | Append-only, hash-chained JSONL audit trail. |
| `batch_runner.py` | Concurrent batch driver over the CSV, auditing every row. |
| `evaluator.py` | ROI dashboard rendered from the audit log with `rich`. |
| `generate_stress_data.py` | 25-row adversarial corpus + expected-disposition manifest. |
| `tests/test_agent.py` | Guardrail, precedence, boundary, and execution tests. |
| `tests/test_audit.py` | Record completeness, `confidence_rationale`, tamper evidence. |
| `tests/test_batch_runner.py` | Row accounting, outage resilience, fail-closed auditing. |
| `tests/test_evaluator.py` | Metric arithmetic and the honesty constraints. |
| `tests/test_suite.py` | Guardrails, adversarial corpus conformance, resilience. |
| `data/failed_payments.csv` | Generated fixture: 100 failed transactions, 70% soft / 30% hard. |

### `models.py`

* `DeclineCode` — gateway decline codes modelled on Stripe/Adyen responses.
* `DeclineType` / `DECLINE_TAXONOMY` — the single source of truth mapping each
  code to `soft` (transient, retryable) or `hard` (terminal for that credential).
  `expired_card` is **hard**: the stored credential can never authorize again,
  even though the customer is recoverable via a card-update request.
* `FailedTransaction` — `id`, `amount`, `decline_code`, `days_overdue`,
  `contact_attempts`, `customer_ltv`, plus derived `decline_type` /
  `is_retryable`.
* `RecoveryAction` — the closed set of actions the system may take, split into a
  policy-owned tier (`email_for_new_card`, `halt_and_churn`, `escalate_to_sales`)
  and a model-owned tier (`silent_retry`, `send_discount`, `delay_retry`).
* `LLMAction` / `LLMRecoveryProposal` — the narrow projection the LLM answers
  under. The model is *structurally* unable to return a policy-owned action:
  those strings are not in the JSON schema it decodes against.
* `RecoveryDecision` — `transaction_id`, `action_taken`, `rationale`,
  `escalated_to_human`, with a validator preventing an `escalate_to_human`
  action from shipping with the escalation flag unset.

Both models are frozen and `extra="forbid"`, so a typo'd field is an error
rather than a silently ignored attribute.

## Quickstart

```bash
pip install -r requirements.txt
python3 data_generator.py                          # 100 rows -> data/failed_payments.csv
python3 data_generator.py --rows 5000 --seed 7     # larger eval set
python3 data_generator.py --soft-ratio 0.5 --output data/hard_skewed.csv
```

The generator is deterministic: the same `--seed` always produces a
byte-identical CSV. The soft/hard mix is allocated exactly rather than sampled,
so a 100-row file is 70/30 on the nose instead of landing anywhere in the
±4.6-point band an independent Bernoulli draw would give you.

### `agent.py`

Two tiers, in this order:

```
FailedTransaction -> PolicyEngine.evaluate() -> [rule fired?] -> RecoveryDecision
                                                     |
                                                    (no)
                                                     v
                                        DecisionClient.propose()  (JSON schema)
                                                     v
                                             RecoveryDecision
                                                     v
                                          execute()  (mocked side effects)
```

**`PolicyEngine`** — hardcoded stopping rules, evaluated in order, first match
wins. No network, no tokens, no model judgement:

| # | Rule | Condition | Action |
| --- | --- | --- | --- |
| 1 | `hard_decline_terminal` | `decline_code` is a hard decline | `email_for_new_card` |
| 2 | `contact_fatigue_exhausted` | `contact_attempts >= 3` | `halt_and_churn` |
| 3 | `high_value_aged_receivable` | `days_overdue > 14` **and** `customer_ltv > 500` | `escalate_to_sales` |

Rules are a declarative ordered tuple rather than an `if`/`elif` chain, so
precedence is inspectable, each rule is unit-testable in isolation, the firing
rule's name lands in the audit log, and thresholds live in one
`PolicyThresholds` object that finance can tune per segment.

Anything surviving all three is — by construction — a soft decline with fewer
than three touches that is either recent or low-value. That is the only traffic
the LLM sees, and on the bundled fixture it is 43% of the queue: **57% of rows
are decided with zero LLM calls.**

Note the rule 2 / rule 3 interaction: an aged, high-value account already
contacted three times is churned rather than escalated, because fatigue is
checked first. That is a deliberate trade-off, and reordering the rule tuple
(see `test_rule_order_is_swappable`) flips it.

**LLM tier** — `AnthropicDecisionClient` calls `client.messages.parse(...)` with
`output_format=LLMRecoveryProposal`, so the response is schema-constrained and
returned as a validated Pydantic instance. `transaction_id` is filled in from
our own record, never from the model, so a hallucinated id cannot misroute a
real action. On any API failure or refusal the agent degrades to `delay_retry`
— the reversible option — and marks the outcome `fallback` rather than dropping
the row.

**Execution** — `execute()` dispatches through the `EXECUTORS` registry to
mocked side effects (card-update email, churn write-off, CRM task,
re-presentment, coupon, scheduled retry). A startup check fails loudly if any
`RecoveryAction` lacks an executor. Swapping the registry for live callables is
the only change needed to go real.

## Running the agent

```bash
python3 agent.py --offline                        # stub tier, no API key needed
python3 agent.py --offline --execute --verbose    # + mocked side effects and rationales
python3 agent.py --limit 20 --json data/decisions.json   # live Claude calls
python3 -m pytest tests/ -q
```

The live path needs credentials — `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`,
or an `ant auth login` profile. `--offline` swaps in `StubDecisionClient`, a
deterministic stand-in (not a model, and not the fallback path) so the pipeline
and tests run without network access.

## Batch processing and the audit trail

```bash
python3 batch_runner.py --limit 10 --offline --sample-per-source   # 10-row test batch
python3 batch_runner.py --workers 8                                # full file, live Claude
python3 audit.py audit/recovery_audit.jsonl                        # verify the chain
```

### `batch_runner.py`

Rows are fanned out across a thread pool (the work is I/O-bound, so the GIL is
not a factor), while **audit writes happen on the main thread as futures
complete** — the hash chain is linked in one place and no `fsync` storm forms
across workers. Records land in completion order, not input order: a batch that
dies halfway should have durably logged everything it finished, and
`row_number` on every record recovers the input ordering.

Nothing can be silently lost:

| Failure | Handling |
| --- | --- |
| Row fails schema validation | Logged as `ingest_failure`, run continues |
| API error, refusal, or client bug | Row degrades to `delay_retry`, marked `fallback` |
| Audit record cannot be written | **Batch aborts.** Acting on an unrecorded decision is the one failure a compliance system must not tolerate |
| `Ctrl-C` | Stops scheduling, seals the log with an `interrupted` summary |

`processed + ingest_failures == total_rows` is asserted by the test suite, so
the audit log always accounts for every input row.

### `audit.py`

One JSONL record per transaction, carrying the input data, the policy result
(including the thresholds and rule ordering **in force at decision time**), the
LLM's exact JSON output, the chosen action, and a `confidence_rationale`.

**JSONL over SQLite** — the record is a nested document, the access pattern is
append-then-read-sequentially, and a single-writer append-only text file has a
far smaller corruption surface under a crash than a B-tree. A SQLite mirror is
reasonable for indexed querying later; it is not where the immutable record
should live.

**Hash chain** — each record carries `prev_hash` and a `record_hash` over its
canonical JSON. Editing, deleting, or reordering any record breaks every hash
after it:

```
before: chain intact: 11 records verified
edit seq=2, halt_and_churn -> silent_retry
after : CHAIN BROKEN at sequence 2: record_hash does not match content
forger recomputes that hash -> CHAIN BROKEN at sequence 3: prev_hash does not match
```

Forging one record requires rewriting every record after it. This does not
replace filesystem permissions or WORM storage — it is the layer that tells you
those failed.

**`confidence_rationale`** is worded differently per tier because the basis
genuinely differs, and flattening them into one reassuring sentence would be
the dishonest option:

* `CERTAIN (deterministic).` — cites the arithmetic: *"contact_attempts=4 met
  or exceeded the fatigue ceiling of 3. No model was consulted; the outcome is
  reproducible from the input row and the recorded thresholds alone."*
* `HIGH|MEDIUM|LOW (model self-reported).` — the model's own calibrated
  confidence, the schema it was constrained to, the guardrails it cleared, and
  its stated basis.
* `NONE (degraded).` — *"No model judgement was available (API error 529). …
  This row carries no decision confidence and must be re-adjudicated."*

Chains continue across runs, so a compliance trail spans the life of the
system rather than restarting each batch.

## ROI evaluation

```bash
python3 evaluator.py                              # dashboard for the latest run
python3 evaluator.py --all-runs                   # aggregate, latest decision per transaction
python3 evaluator.py --export-svg report.svg      # crisp, scalable artifact
```

Four metrics, computed only from the audit log — no figure is entered by hand:

1. **Total revenue at risk** — the sum of every failed charge, split soft/hard.
   LTV exposure is tracked separately, because the charge and the relationship
   are different quantities.
2. **Projected recovery** — the 60% / 20% assumptions applied to
   `silent_retry` and `email_for_new_card`.
3. **Actions blocked by stopping rules** — per rule, with the value held.
4. **Exception list** — rows that failed processing: `UNPROCESSED` (never
   parsed) and `DEGRADED` (adjudicated without model judgement).

### Why the recovery figure says "projected", not "measured"

It applies assumptions to actions taken. The execution layer is mocked, so not
one charge has been re-presented to an issuer and no settlement data exists. A
number derived from an assumption is a model output, and the first reviewer to
ask *"measured how?"* would find nothing behind it.

So the report makes the distinction impossible to miss: the projected column
sits beside a `Measured` column reading `no data`, the assumed rate prints on
every row that has one, and the assumptions panel states the provenance. When
real settlement outcomes arrive they fill the `Measured` column and the two can
finally be compared — which is the entire reason for keeping them apart now.

Three further constraints keep the numbers defensible:

* **Unmodelled actions contribute exactly zero.** Only two of six actions carry
  a rate, so the projection is a floor over a subset, not a forecast.
  `$14,395.82` of gross exposure is *excluded* rather than estimated.
* **Blocks are split by basis.** A retry on a hard decline is *provably* futile
  — the taxonomy guarantees failure — so preventing it is a demonstrable
  saving. Halting outreach after three attempts is a policy choice whose
  correctness this data cannot prove, and it is labelled `policy choice`
  instead of being folded into the same total.
* **Write-offs are never recovery.** `halt_and_churn` abandons its receivable;
  that money stays in revenue at risk and contributes nothing to the projection.

The hash chain is verified before any figure is printed. A broken chain renders
a full-width banner (*"These figures are derived from a log that cannot be
trusted. Do not report them."*) and exits non-zero, because a report is only as
trustworthy as the log beneath it.

## QA suite

```bash
python3 generate_stress_data.py            # writes data/stress_test.csv + manifest
python3 -m pytest tests/ -q                # 277 tests
python3 -m pytest tests/test_suite.py -q   # guardrails, corpus, resilience only
python3 batch_runner.py --input data/stress_test.csv --lenient --offline
```

### Guardrail invariants

The suite asserts the properties that must hold on *every* input, not just
representative cases: no hard decline in the taxonomy can produce a retry
action or reach the model (asserted with a spy client that records calls); the
fatigue ceiling fires at exactly `>= 3` with the whole 0–5 curve pinned so an
off-by-one anywhere fails; and escalation requires both inequalities to be
strict on both axes.

### Unknown decline codes

Processors add codes without notice and disagree on spelling. Three changes
came out of the QA pass:

* **`DeclineType.UNKNOWN`** — a code absent from the taxonomy is neither soft
  nor hard. Guessing soft retries a possibly stolen card; guessing hard tells a
  customer with a good card that it is dead. It routes to a human.
* **`unknown_decline_quarantine`** runs *first* in the rule order and returns
  `halt_for_manual_review`. An unclassifiable code must not be routed by any
  rule that assumes it knows whether the credential is alive.
* **`DECLINE_CODE_ALIASES`** resolves other processors' spellings
  (`card_expired` → `expired_card`, `account_closed` → `invalid_account`,
  `do_not_honour` → `do_not_honor`) so a known code in disguise is normalised
  rather than quarantined.

`FailedTransaction.from_raw()` applies this leniently and preserves the
gateway's original string in `raw_decline_code`; `batch_runner --lenient`
enables it. Strict construction still rejects unknown codes outright, so the
choice is explicit rather than silently permissive.

### Adversarial corpus

`data/stress_test.csv` is 25 hostile rows across four categories — malformed
amounts (`$0.00`, `-$50.00`, `NaN`, `Infinity`, `1E999`, `$49.00`, `1,299.00`),
missing fields, unknown/novel codes, and extreme-but-valid outliers. Each
declares an expected disposition in `stress_test.manifest.json`, and the suite
asserts every row against it in both ingestion modes:

| Disposition | Rows | Meaning |
| --- | --- | --- |
| `rejected` | 15 | Must fail validation and be logged as `ingest_failure` |
| `quarantined` | 4 | Parses under `--lenient`, then halts for manual review |
| `normalised` | 3 | Code is a known one in disguise; resolved, then adjudicated |
| `adjudicated` | 3 | Hostile but valid — must be processed, not dropped |

A corpus that only proves "it didn't crash" proves very little. The strongest
assertion is that no row dispositioned `rejected` or `quarantined` ever
produces a retry action.

### Resilience

Real Anthropic SDK exception instances — `APITimeoutError`, `RateLimitError`,
`InternalServerError`, `APIConnectionError`, `AuthenticationError`,
`NotFoundError` — plus unexpected client bugs are driven through the live code
path. Every one degrades to **`HALT_FOR_MANUAL_REVIEW`**, the safe deterministic
default, with the failure cause recorded and the batch completing.

`halt_for_manual_review` replaced `delay_retry` as the fallback because a
degraded row has had *no* judgement applied to it. Guessing an action — even a
mild one — would put an unreviewed decision into the same audit trail as
reviewed ones. Stopping and handing the row to a person keeps that distinction
visible and costs only latency. The suite also asserts the safe default never
retries, discounts, or churns, and that it has a registered executor.
