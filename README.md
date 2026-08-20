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
| `tests/test_agent.py` | Guardrail, precedence, boundary, and execution tests. |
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
