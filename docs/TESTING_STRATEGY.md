# Testing Strategy

**No result is reported unless it was actually run.** Every reported metric records its
command, git SHA, data version, seed and hardware.

## 1. Test pyramid

| Level | Scope | Tools | Runs |
|---|---|---|---|
| Unit | Pure functions, scratch algorithms, domain logic | pytest, Hypothesis | Every commit (CI) |
| Reference tests | Scratch implementation vs library (NumPy, scikit-learn, PyTorch), with a numeric tolerance | pytest + `np.testing.assert_allclose` | CI |
| Integration | API + real Postgres/Redis (Docker/testcontainers or local services) | pytest, httpx | CI |
| Contract | API schemas (OpenAPI), Pydantic contracts, structured LLM output schemas | pytest, schemathesis (optional) | CI |
| End-to-end | Key user journeys through API (and UI later) | pytest, Playwright (later) | Pre-merge for affected areas |
| Security | Tenant isolation, authz, injection/red-team suites, dependency audit | pytest, pip-audit | CI |

## 2. ML-specific testing

- **Data tests:** schema, ranges, nulls, uniqueness, freshness, distribution checks.
- **Model sanity tests:** overfitting one batch, invariance and directional-expectation tests,
  minimum-performance tests on a fixed slice, and the determinism of the training setup.
- **Leakage tests:** point-in-time checks; the target is not derivable from features.
- **Evaluation gates:** a model is promoted only if it beats the current champion and the
  baseline on the agreed metric, with confidence intervals where relevant.

## 3. LLM / RAG / agent evaluation

- Golden datasets (synthetic or hand-written, versioned in `evals/`).
- Retrieval: recall@k, MRR, nDCG. Generation: faithfulness, relevance, correctness, citation
  accuracy.
- LLM-as-judge is used only after its agreement with human labels has been measured.
- Agents: task success rate, tool-call accuracy, steps, cost and latency per task, safety
  violations.
- Non-determinism: fixed seeds and temperature 0 where possible; otherwise repeated runs with
  mean ± CI reported.

## 4. Benchmarks

Latency (p50/p95/p99), throughput, memory, model size and cost per request. Benchmarks
record hardware (Apple M2, 16 GB) and are compared only like-for-like.

## 5. Quality gates (CI, from Phase 01.14)

`ruff check` · `ruff format --check` · `mypy --strict` (on typed packages) · `pytest` with
coverage (≥80% on domain/scratch code; coverage is a signal, not a goal) · `pip-audit` · eval
gates (from Phase 03).

## 6. Documentation checks (current phase)

For documentation-only PRs: Markdown lint and an internal link check are run locally; the
results are reported in the PR.

## 7. Verification beyond the default suite

Run before major releases; results are recorded in [VERIFICATION_REPORT.md](VERIFICATION_REPORT.md).

- **PostgreSQL:** `COGNIVEX_TEST_DATABASE_URL=postgresql+psycopg://… uv run pytest apps/api`
  (also a CI job). SQLite ignores column lengths and integer ranges.
- **Order independence:** `uv run --with pytest-randomly pytest -p randomly` with a few seeds.
- **API fuzzing:** `uvx schemathesis run http://localhost:8000/openapi.json --header "X-API-Key: …"
  --checks not_a_server_error`. Any 5xx is a bug.
- **Full stack:** `docker compose up --build`, then the capstone journey over HTTP. This catches
  Linux/ARM-only problems that macOS tests miss.
