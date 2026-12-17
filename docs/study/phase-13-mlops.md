# Phase 13: MLOps and LLMOps

**What was built**

* `cognivex_ml.mlops` (from scratch):
  * **drift statistics:** PSI, KS, Jensen-Shannon, chi-square, and a **Page-Hinkley**
    concept-drift detector
  * **model-comparison tests:** McNemar, paired bootstrap
  * **latency percentiles**
  * a mini **experiment tracker** with data fingerprints
* `apps/api`:
  * a **model registry** with stages, lineage, a **statistical promotion gate** and **rollback**;
    churn serving now follows the registry
  * **drift monitoring** for churn
  * a **Prometheus** `/metrics` endpoint and **span tracing** (`Server-Timing`)
  * a bounded **model cache**
  * **ONNX export** with an ONNX Runtime benchmark
  * a **load-test** tool

---

## 1. Why MLOps

A model in a notebook is about 10% of the work. In production you must answer:

* *Which model is serving?*
* *What was it trained on?*
* *Is the new one really better?*
* *Is the world still like the training data?*
* *How fast is it and where does the time go?*
* *How do I undo a bad release?*

Each section below answers one of these. **LLMOps** adds prompt and version tracking, token
cost, eval sets and tracing of multi-step chains. Phases 07, 08 and 11 already built usage
accounting, RAG evaluation and agent traces; this phase adds the shared infrastructure.

## 2. Experiment tracking and reproducibility (`tracking.py`)

A run records parameters, metrics per step, a **data fingerprint** (SHA-256 of array bytes
plus shape and dtype), the git revision and library versions. Same data hash + same code + same
seed means the run can be reproduced. Runs are append-only JSONL, so they diff in Git.

**Tools compared:**

* **MLflow** does the same with a UI, artefact store and registry. It wasn't added: it pulls a
  large dependency tree and a server for what JSONL does here.
* **DVC** versions large datasets by content hash in remote storage. Our datasets are generated
  deterministically from seeds, so the seed *is* the version.

Adopt either when datasets come from outside or a team needs the UI.

## 3. Model registry (`modules/mlops/registry.py`)

**Stage machine:** candidate → staging → production → archived.

* **Exactly one production version** per model and tenant, enforced by a **partial unique
  index** (`UNIQUE(tenant_id, name) WHERE stage = 'production'`). A test proves the database
  rejects a second production row. Application checks alone race when two promotions run at
  once.
* **Lineage** is copied from training metadata: train/test windows, features, algorithm,
  artefact SHA-256, plus who registered and who promoted.
* **Serving reads the registry:** `/v1/insights/churn/scores` loads the *production* version,
  not the newest file. Training a model no longer silently changes production (tested: after
  rollback, scores come from v1).
* **Rollback** restores the most recently served archived version.

**Promotion gate** (churn): both models are scored on the same forward holdout, the most recent
30% of snapshot dates.

* **Paired bootstrap CI** of the AUC difference. The challenger must be **non-inferior**: the CI
  lower bound must be at least −0.01.
* **McNemar's test** on decisions at threshold 0.5. Only *discordant* cases (one model right, the
  other wrong) carry information. Under H0 they split 50/50, so b ~ Binomial(b + c, ½).
* **Minimum AUC** of 0.6.

| Challenger | Result |
|---|---|
| Retrained on the same data | Passed (difference 0) |
| Constant-score dummy (AUC 0.5) | **Blocked**, 409 with the evidence attached |

Why paired tests? Both models see the same examples, so pairing removes the "which examples
landed in the test set" variance, giving narrower intervals for the same data.

**Bug found:** `POST /registry/churn/rollback` was captured by the earlier
`/registry/{name}/{version}` route, because Starlette matches routes in order. Specific routes
must be declared first.

## 4. Drift (`drift.py`, `GET /v1/mlops/churn/drift`)

| Statistic | What it measures | Notes |
|---|---|---|
| **PSI** | Σ (c − r) ln(c / r) over reference-quantile bins | Symmetrised KL. Below 0.1 stable, 0.1–0.25 watch, above 0.25 drift |
| **KS** | Largest gap between empirical CDFs | Equal to SciPy. With big samples p-values flag trivial shifts, so track D |
| **JS divergence** | Symmetric, bounded [0, 1] | Finite even with disjoint support (KL isn't) |
| **Chi-square** | Categorical homogeneity | Equal to SciPy |

**Quantile bins from the reference** keep skewed features (order value) from collapsing into one
bin (tested on log-normal data).

**Churn monitor:** compares features at the end of the training window with features at
`as_of`, plus the PSI of the *predictions*.

| Check | Result |
|---|---|
| Same date | No drift, prediction PSI below 0.01 |
| Mid-2027 (no orders since the data ends) | `recency_days` drifts; recommendation: **retrain** |

**Concept drift** (P(y|x) changes) is invisible without labels. **Page-Hinkley** watches the
error stream: m_t = Σ (x − mean − δ), alarming when m_t − min m exceeds a threshold. It was tuned
on 50 seeds of a 10% → 40% error jump:

| δ / threshold | False alarms | Median detection delay |
|---|---|---|
| 0.01 / 3 | 48 / 50 | 12 samples |
| **0.05 / 8 (chosen)** | **0 / 50** | **28 samples** (max 62) |

Delay and false alarms always trade off.

## 5. Observability (`core/observability.py`)

**Metrics** (Prometheus text format, admin-only `/metrics`):

* Request counter by route, method and status.
* Latency **histogram** (buckets, sum, count). Percentiles are computed server-side from
  buckets, so replicas aggregate correctly; averaging per-replica p99s is meaningless.
* Predictions per model version.
* Labels use the **route template** (`/v1/mlops/registry/{name}/{version}/promote`) to avoid a
  time series per id (cardinality explosion). Tested.

**Tracing:** `span("name")` times a block, and spans are collected per request in a ContextVar.
They're logged with the request id and returned as `Server-Timing:
model_load.churn;dur=13.4, churn.score;dur=29.9, total;dur=50.1`, which shows up in browser dev
tools. OpenTelemetry generalises this across services (the `traceparent` header plus
exporters).

## 6. Performance: load test, cache and ONNX

**Load test** (`python -m cognivex_api.modules.mlops.loadtest`): closed-loop virtual users,
measured in-process.

| Endpoint | Users | req/s | p50 | p99 |
|---|---|---|---|---|
| `/health` | 1 | 1230 | 0.7 ms | 1.5 ms |
| `/health` | 20 | 1874 | 10.4 ms | 12.7 ms |
| churn scores (before cache) | 1 | 22 | 44 ms | 58 ms |
| churn scores (before cache) | 8 | 13.7 | 487 ms | 1120 ms |
| churn scores (with cache) | 1 | 31 | 31 ms | 65 ms |
| churn scores (with cache) | 8 | 19.8 | 337 ms | 954 ms |

**Reading it:**

* **The spans found the waste.** Unpickling and checksumming the model took 13 ms of every
  ~48 ms request. Versions are immutable, so a bounded LRU cache keyed by (tenant, name, version)
  is safe. Load time fell to 0.2 ms.
* **Security trade-off:** a file tampered with *after* first load isn't noticed until the cache
  evicts it or the process restarts. Fresh loads still verify the checksum (tested). Phase 14
  adds signing.
* **More users still meant less throughput.** Scoring is CPU-bound pandas/NumPy and SQLite work
  in FastAPI's thread pool. Under Python's GIL, threads add contention, not parallelism. Fixes:
  more worker *processes* (`uvicorn --workers N` or more replicas), or precompute scores in a
  batch job and serve them from a table.
* **Closed-loop tools under-report overload latency** (coordinated omission). Use k6, vegeta or
  Locust (open-loop) for capacity planning.

**ONNX** (`POST /v1/mlops/vision/export`): the vision CNN exported with
`torch.onnx.export(dynamo=True)` and a dynamic batch dimension. Weights are kept inline
(`external_data=False`), because the first export wrote a separate `.data` file and loading from
bytes failed. File size is 74 KB.

| Batch | Max \|Δ\| vs PyTorch | PyTorch p50 / p99 | ONNX Runtime p50 / p99 | Speed-up (p50) |
|---|---|---|---|---|
| 1 | 1.3e-7 | 0.33 / 0.35 ms | 0.13 / 0.15 ms | 2.5× |
| 32 | 5.4e-7 | 7.3 / 20.6 ms | 3.9 / 5.8 ms | 1.9× |

Measured single-threaded, on one machine. ONNX Runtime wins by fusing operators, planning memory
once and skipping per-layer Python dispatch. It also removes PyTorch (hundreds of MB) from the
serving image.

## 7. Testing lesson: a flaky test found

The Phase 12 bandit test asserted P(best) > 0.9 after 400 simulated visitors, but assignment uses
unseeded randomness. Simulating 200 seeds showed it **failed 28% of the time**; it had passed CI
by luck. With 800 visitors, P(best) never fell below 0.83, so the test now uses 800 visitors and
a bound of 0.75.

**Rule:** for stochastic tests, measure the failure rate over many seeds, then set bounds with a
margin.

## 8. CI/CD and retraining (how it fits together)

1. **CI** (GitHub Actions): lint, strict types and tests on every PR.
2. **Train** (an admin endpoint or a scheduled job) produces a new artefact.
3. **Register** it as a candidate with lineage.
4. **Promote:** the gate compares it with the champion on a shared holdout. If it fails, it's
   blocked with evidence.
5. **Serve** the registry's production version. Metrics and traces watch it.
6. **Monitor drift** to trigger retraining (step 2). Roll back in one call if production
   metrics degrade.

## 9. Interview questions

1. Why does a partial unique index beat an application check for "one production model"?
2. Explain McNemar's test. Why are concordant pairs ignored?
3. What does a paired bootstrap preserve that two independent bootstraps don't?
4. PSI is 0.3 on a feature but model accuracy is unchanged. What do you do?
5. How do you detect concept drift when labels arrive 90 days late?
6. Why must Prometheus labels use route templates? What's cardinality explosion?
7. Why can you aggregate histograms across replicas but not p99s?
8. Your endpoint gets slower with more threads. Explain and fix it.
9. What does ONNX Runtime do that eager PyTorch doesn't?
10. A test passes 72% of the time. How do you fix it properly?
