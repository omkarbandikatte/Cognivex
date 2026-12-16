# Phase 02: Data engineering

**What was built**

* `cognivex_ml.data`: streaming algorithms (tumbling and sliding windows, reservoir sampling,
  Count-Min sketch, a streaming z-score detector) and feature transformers (standard and
  min-max scaling, one-hot encoding).
* `apps/api/modules/ingestion`: CSV order ingestion with an extract → transform → validate →
  load pipeline, a data-quality report, quarantined rejects, PII masking and idempotent loads.
* `apps/api/modules/features`: point-in-time customer features (RFM).
* A streaming simulation and detector: `uv run cognivex stream-demo`.

---

## 1. Why data engineering comes first

Models are only as good as their data. In production, most ML failures are data failures:
silent schema changes, duplicates, leakage, wrong units or stale features. The pipeline's job
is to make **every row accounted for** and **every transformation reproducible**.

## 2. The ingestion pipeline

**File:** `apps/api/src/cognivex_api/modules/ingestion/pipeline.py`

```mermaid
flowchart LR
    A[CSV upload ≤5 MB] --> B[extract: parse, normalise headers, required columns]
    B --> C[transform: trim, drop duplicates, parse dates, mask PII]
    C --> D[validate: Pydantic OrderRow + referential checks]
    D -->|valid| E[load: one transaction, skip existing external_ref]
    D -->|invalid| F[rejections with line + reason]
    E --> G[IngestionRun + quality report]
    F --> G
```

| Principle | How it's implemented |
|---|---|
| Schema contract | `schemas.OrderRow`: types, ranges (`quantity > 0`), no future dates, max lengths |
| Never drop silently | `rows_received = duplicates + rejected + valid`; rejections keep a line number and reason |
| Idempotency | Unique `(tenant_id, external_ref)`; re-uploading loads 0 orders (tested) |
| Atomic load | Valid rows commit together, so there are no half-loaded files |
| Quality metrics | Null rate per column, duplicates, rejections, PII counts in the report |
| Security | 5 MB limit (413), analyst role required, runs are tenant-scoped (404 for other tenants) |

**Why 404, not 403, for another tenant's run?** A 403 confirms the resource exists. Returning
404 doesn't leak that information.

## 3. PII masking

**File:** `ingestion/pii.py`

Regexes catch structured identifiers: email addresses, phone numbers (digit groups with
separators) and card numbers. Card numbers are confirmed with the **Luhn checksum**: double
every second digit from the right, subtract 9 from anything over 9, and check that the sum
mod 10 is 0. Without that check, ordinary 13–19-digit ids would be masked. Names and addresses
need NER (Phase 05). Mask before storage, and before any text reaches an LLM (Phase 07).

## 4. Streaming algorithms

**File:** `packages/cognivex_ml/src/cognivex_ml/data/streaming.py`

| Algorithm | Idea | Guarantee |
|---|---|---|
| Tumbling window | Bucket `floor(t / size)`; emit when the bucket changes | Exact totals per bucket |
| Sliding window | Deque plus a running sum; evict from the left | O(1) amortised per event |
| Reservoir sampling (Algorithm R) | Item i replaces a random slot with probability k/(i+1) | Every item is kept with probability k/n |
| Count-Min sketch | d hash rows × w counters; estimate = min over rows | Never under-counts; error ≤ (e/w)·N with probability 1−e^{−d} |
| Streaming z-score | Welford mean/variance; flag \|z\| > threshold; don't learn from anomalies | O(1) memory |

**Batch vs streaming:** batch processes bounded data with full context, which is simple and
cheap. Streaming processes events as they arrive, giving low latency at the cost of state,
ordering and late-data problems. Kafka isn't used yet because the volumes here are tiny. The
consumer logic, though, is exactly what a Kafka or Event Hubs consumer would run.

## 5. Feature engineering and leakage

**Files:** `cognivex_ml/data/features.py`, `modules/features/service.py`

* **Fit on training data only.** Scalers learn mean and std (or min and range) in `fit`. If you
  fit on the full dataset before splitting, test-set statistics leak into training.
* **One-hot with unknown categories:** production always sees new values, and they encode as
  all zeros instead of crashing.
* **RFM features:** recency, frequency and monetary value, plus average order value, tenure and
  orders in the last 90 days.
* **Point-in-time correctness:** features are computed *as of* a date using only earlier orders
  (`test_customer_features` checks this). Without it, a churn model would "see the future".

## 6. Run it

```bash
make check
uv run cognivex stream-demo          # predict: which minutes are flagged?
make api   # then POST a CSV to /v1/ingestion/orders from the /docs page
```

## 7. Interview questions

1. Your nightly job loaded the same file twice. How do you make loads idempotent?
2. What goes in a data-quality report, and why must the row counts reconcile?
3. Explain reservoir sampling and prove the k/n probability for the last item.
4. Why does a Count-Min sketch never under-count? How do width and depth affect the error?
5. What's data leakage? Give two ways scaling or feature computation can leak.
6. When would you introduce Kafka instead of a batch job? What new problems appear?
7. How does the Luhn check reduce false positives in card masking?
8. Why return 404 instead of 403 for another tenant's resource?
