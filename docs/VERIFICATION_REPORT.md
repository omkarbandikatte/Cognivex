# Full-Project Verification Report

A deliberate attempt to break Cognivex after all 16 phases were built. Every number below was
measured on the machine noted, on the commit that adds this file. Nothing is estimated.

**Environment:** Apple M2, 16 GB, macOS; Python 3.12 via uv; Docker Desktop (Linux ARM64 VM);
PostgreSQL 16 + pgvector 1.0.0 in a throwaway container. No cloud resources were used.

## 1. Layers tested

| Layer | How | Result |
|---|---|---|
| Fresh clone | `git clone` → `uv sync --locked` → `make check` | Installs in ~10 s; lint, mypy strict and all tests pass |
| Unit + API tests (SQLite) | `make check` | **261 passed**, 0 failed; ruff and `mypy --strict` clean |
| Coverage | `pytest --cov` | **96 %** of 7,309 statements (gaps closed: see §3) |
| Test independence | `pytest-randomly`, seeds 303, 404, 505, 606, 707 | Found order-dependent tests and two hidden 500s → fixed; then **261 / 261 in every order** |
| PostgreSQL | API suite with `COGNIVEX_TEST_DATABASE_URL` pointing at Postgres 16 | **127 / 127 passed** (after fixes) |
| Migrations | Postgres: `upgrade head` → `alembic check` → `downgrade base` → `upgrade head` | No model/migration drift; full round trip |
| Concurrency | 8 threads × 80 audit writes (SQLite); 4 processes × 50 (Postgres) | Hash chain valid over 400 events, no 500s |
| API fuzzing | Schemathesis 4.36 on the OpenAPI schema (coverage, fuzzing and stateful phases) | Round 1: 7 crash classes → fixed. Final round: **4,323 cases, 0 server errors** |
| Container | Build image, run as uid 10001, `/health`, `/ready`, auth, headers | Starts in ~11 s; ~302 MiB |
| Full stack | `docker compose` (API container + Postgres) with all 10 migrations | Capstone journey over real HTTP: **61 / 61 steps** as expected (after one fix) |
| Load | `cognivex_api.modules.mlops.loadtest` against the container | See §4 |
| Rate limiting | 300 concurrent requests on one key | 137 served, 163 → 429; other keys unaffected |
| Secrets in history | Pattern scan of all 90 commits (keys, tokens, private keys, connection strings) | None found; no `.env` or `private/` file was ever committed |

## 2. Bugs found and fixed

Each one has a regression test, so it cannot come back silently.

| # | Found by | Bug | Fix |
|---|---|---|---|
| 1 | Postgres suite | `ingestion_runs.status` was `VARCHAR(20)`; `completed_with_rejections` is 25 chars. SQLite ignores lengths, so only Postgres failed | Column widened to 40 + migration `3181e2343b0e` |
| 2 | Concurrency test | Two writers could read the same "previous hash" and fork the audit chain → `IntegrityError` → 500 | Process lock + per-tenant `pg_advisory_xact_lock` on Postgres |
| 3 | Fuzzing | Context fitting could drop the *user* message when the system prompt was huge | Input truncated; `ContextOverflowError` → **413** instead of a silent wrong answer |
| 4 | Fuzzing | Path ids ≥ 2³¹ overflowed the integer column → 500 | `DbId` type: 1 … 2,147,483,647, else 422 |
| 5 | Fuzzing | Temperature near 0 produced NaN probabilities in sampling → 500 | Temperature limited to 0.05 – 2.0 |
| 6 | Fuzzing | Seeds ≥ 2³² crashed NumPy/PyTorch seeding → 500 | `Seed` type: 0 … 2³²−1 |
| 7 | Fuzzing | Customer segmentation at a date with no buyers → NaN in KMeans → 500 | Only active customers are clustered; too few gives 422 |
| 8 | Fuzzing | Empty CSV upload raised `EmptyDataError` → 500 | Treated like any unreadable file → 422 |
| 9 | Compose stack | On Linux ARM64 the PyTorch CPU build's oneDNN LSTM *inference* path fails ("could not create a primitive"): training worked, forecasting gave 500. macOS never reaches this code path | oneDNN disabled on Linux ARM64 only, at app start (`core/torch_runtime.py`) |
| 10 | Random order | Drift used the latest artifact when nothing was promoted; an artifact without `train_window` metadata gave `KeyError` → 500 | Clear **409** with an explanation |
| 11 | Random order | Churn scores read `meta["algorithm"]` (a display label) and crashed with 500 when it was missing | Falls back to `"unknown"` |
| 12–16 | Random order | Five tests depended on what earlier tests left behind (registry state, shared token budget, saved artifacts, recorded metrics) | Each test now sets up or measures its own state |

Also fixed:

- **Deprecations:** scikit-learn `C` → `alpha`, SQLAlchemy `Result.tuples()`, and a PyTorch
  tensor-to-float conversion. Test warnings dropped from 22 to 3.
- **Docker layering:** dependencies are installed in their own layer, so a code-only change no
  longer reinstalls ~1 GB of wheels. Rebuild time is now dominated by copying the virtualenv out
  of the build stage.
- **CI:** a new `postgres` job runs the migration round trip and the API suite against
  PostgreSQL on every PR, so bug #1's class is caught automatically.

## 3. Coverage gaps closed

New tests (`apps/api/tests/test_gaps_and_failure_modes.py`) exercise code the suite never ran:

- 503 when every LLM provider is down
- 429 when a tenant's token budget is used up, which must not affect other tenants
- the audit-log endpoint (admin-only, tenant-scoped)
- `lora_finetune`
- the CLI (`init-db`, `seed`, `stream-demo`)
- the load-test tool
- the oneDNN platform rule

## 4. Load test (container on Docker Desktop, 8 vCPU VM)

| Endpoint | Users | Duration | Requests | Throughput | p50 | p95 | p99 | Errors |
|---|---|---|---|---|---|---|---|---|
| `GET /health` | 20 | 5 s | 1,121 | 222 req/s | 60 ms | 264 ms | 393 ms | 0 % |
| `GET /v1/insights/churn/scores?top=20` | 10 | 10 s | 96 | 9.4 req/s | 943 ms | 1,743 ms | 1,830 ms | 0 % |

**Reading it.** A single churn request takes 75–180 ms on the server (`Server-Timing`):
65–130 ms of feature building and scoring, with the model already cached. At 10 concurrent users
the median rises to ~940 ms. The requests queue behind CPU-bound pandas work in one process, so
this is a capacity limit, not a latency defect. Recommended remedies (not implemented): score
customers in a daily batch job and serve stored scores, cache features per tenant and day, and
scale out with more replicas (Container Apps scales on concurrent requests).

## 5. Not tested / known limitations

- **Windows:** `scripts/tasks.ps1` has **not been executed**. No PowerShell was available on the
  test machine. The commands are mapped one-to-one from the Makefile, but treat them as unverified
  until run on Windows.
- **Azure:** templates are validated by compiling Bicep and by policy tests only. Nothing was
  deployed, by design (no paid resources without approval).
- **Throughput:** the numbers above come from a laptop VM. They show relative behaviour, not
  production capacity.
- **Commit metadata:** commit author headers carry the author's configured email. That is normal
  Git behaviour, not a leak in the code, but it is visible in a public repository.
- **Remaining warnings:** Starlette's `httpx` test-client deprecation (a dependency issue) and
  KMeans "fewer distinct clusters than k" on tiny test datasets (expected with duplicate points).
