# Revenue Recovery

AI-driven recovery of failed subscription payments: ingest failed charges, decide
the cheapest next action that recovers the revenue, and escalate the cases a
human should own.

## Architecture

| Module | Responsibility |
| --- | --- |
| `models.py` | Domain schemas (Pydantic v2) and the authoritative decline taxonomy. |
| `data_generator.py` | Reproducible synthetic `failed_payments.csv` fixtures. |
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
* `RecoveryAction` — the closed set of actions the agent may take, which is what
  makes its output safely executable by downstream automation.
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
