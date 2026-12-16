# Phase 01: Programming, maths and the platform core

**What was built**

* `packages/cognivex_ml`: scratch linear algebra, statistics, probability, optimisation and
  data structures, each tested against NumPy or hand-computed values.
* `apps/api`: the FastAPI platform core, with configuration, a database with migrations,
  API-key auth with roles, tenant isolation, audit logging, structured logs, and the first
  served model: a **revenue trend** computed with the scratch least-squares fit.

---

## 1. Linear algebra, the language of ML

**File:** `packages/cognivex_ml/src/cognivex_ml/linalg/vectors.py`

| Concept | Formula | Intuition | Where Cognivex uses it |
|---|---|---|---|
| Dot product | \(a\cdot b=\sum_i a_i b_i\) | How much two vectors point the same way | Every neuron, every attention score |
| L2 norm | \(\lVert a\rVert=\sqrt{a\cdot a}\) | Length | Normalising embeddings |
| Cosine similarity | \(\frac{a\cdot b}{\lVert a\rVert\lVert b\rVert}\in[-1,1]\) | Angle only, ignores length | RAG retrieval (Phase 08) |
| Matrix product | \(C_{ij}=\sum_k A_{ik}B_{kj}\) | Many dot products at once | Layers: \(y = Wx + b\) |

**Worked example:** \(a=(1,2,2)\), \(b=(2,0,1)\). Then \(a\cdot b=2+0+2=4\), \(\lVert a\rVert=3\)
and \(\lVert b\rVert=\sqrt5\), so the cosine is \(4/(3\sqrt5)\approx0.596\).

**Shapes rule:** \((n\times k)(k\times m)\to(n\times m)\). The inner dimensions must match. Most
deep-learning bugs are shape bugs.

**Why NumPy is faster than these loops:** the loops are the same maths, but NumPy runs them in
compiled C over contiguous memory with SIMD instructions. There's no per-element Python object
overhead. The scratch version is for understanding, and the tests prove both give the same
answer.

## 2. Statistics and numerical stability

**File:** `stats/descriptive.py`

* **Variance:** \(\frac{1}{n-\text{ddof}}\sum(x_i-\bar x)^2\). Use `ddof=1` (Bessel's correction)
  for a sample. The mean was estimated from the same data, which pulls deviations in.
* **Catastrophic cancellation:** the "shortcut" \(E[x^2]-E[x]^2\) subtracts two huge, nearly
  equal numbers. In `test_welford_is_stable_where_naive_fails`, values around \(10^9\) make the
  naive result wrong by more than 1, while **Welford's algorithm** gets 22.5 exactly. Welford
  updates the mean and the sum of squared deviations one value at a time. That makes it stable,
  and it works on streams (Phase 02).
* **Percentile:** NumPy's default linear interpolation between the closest ranks.

## 3. Probability: Bayes and why precision collapses

**File:** `stats/probability.py`

\[ P(H\mid E)=\frac{P(E\mid H)P(H)}{P(E\mid H)P(H)+P(E\mid\neg H)P(\neg H)} \]

A fraud detector with 99% recall and a 5% false-positive rate, on 1% prevalence, gives a
precision of only **16.7%**. Most alerts are false. The rarer the positive class, the worse
precision gets for the same detector. In ML vocabulary, prevalence is the prior, recall is the
likelihood and precision is the posterior (`precision_from_rates`).

## 4. Calculus and gradient descent

**File:** `optim/gradient_descent.py`

Update: \(w \leftarrow w-\eta\nabla f(w)\). The gradient points uphill, so we step against it.

For \(f(w)=(w-3)^2\): \(f'(w)=2(w-3)\), so after one step the error is
\(e_{t+1}=(1-2\eta)e_t\).

| Learning rate \(\eta\) | Factor \(1-2\eta\) | Behaviour |
|---|---|---|
| 0.1 | 0.8 | Smooth convergence |
| 0.5 | 0 | Converges in one step |
| 1.0 | −1 | Oscillates forever: 1 → 5 → 1 → 5 (tested) |
| 1.5 | −2 | Diverges, so the code raises `FloatingPointError` |

**Gradient checking:** `numerical_gradient` uses central differences,
\(\frac{f(w+h)-f(w-h)}{2h}\), with error \(O(h^2)\). The tests use it to verify analytic
gradients. Phase 04 uses the same trick to verify backpropagation.

**Stable functions** (`optim/stable.py`): `softmax(x) = softmax(x - max(x))`, so `exp` never
overflows, and `sigmoid` is split by sign for the same reason. Every classifier and transformer
relies on these.

## 5. Data structures and complexity

**File:** `dsa/algorithms.py`

| Function | Complexity | Lesson |
|---|---|---|
| `has_duplicates_quadratic` | \(O(n^2)\) time | Compares every pair |
| `has_duplicates` | \(O(n)\) average | A hash set gives \(O(1)\) average membership |
| `top_k` | \(O(n\log k)\) | A min-heap of size k is the core of nearest-neighbour search |
| `LRUCache` | \(O(1)\) get/put | Hash map + ordering; reused for the LLM response cache in Phase 07 |

## 6. Simple linear regression (the first served model)

**File:** `stats/regression.py`

Minimise \(\sum_i (y_i-a-bx_i)^2\). Setting both partial derivatives to zero gives

\[ b=\frac{\sum(x_i-\bar x)(y_i-\bar y)}{\sum(x_i-\bar x)^2},\qquad a=\bar y-b\bar x \]

\(R^2=1-SS_{res}/SS_{tot}\) is the share of variance explained. On Helio's seeded data, the trend
is about +3.7k revenue/month with \(R^2\approx0.27\). The rest is the seasonal wave and noise,
which a straight line can't capture. Phase 03 forecasting adds seasonality.

## 7. The platform core (`apps/api`)

```mermaid
sequenceDiagram
    participant C as Client
    participant M as Middleware
    participant A as Auth (get_principal)
    participant R as Route
    participant DB as Database
    C->>M: GET /v1/insights/revenue-trend (X-API-Key)
    M->>M: assign request id, start timer
    M->>A: resolve key
    A->>DB: SELECT api_keys WHERE key_hash = sha256(key)
    A-->>R: Principal(tenant_id, role)
    R->>R: require_role(ANALYST)
    R->>DB: GROUP BY year, month WHERE tenant_id = ...
    R->>R: fit_line (scratch OLS)
    R->>DB: INSERT audit_events
    R-->>C: JSON + x-request-id
```

| File | Responsibility |
|---|---|
| `core/config.py` | `Settings` from `COGNIVEX_*` env vars (12-factor); no secrets in code |
| `core/db.py` | One engine (connection pool) per process; one session per request via `Depends` |
| `core/security.py` | API keys: random 256-bit tokens with only the SHA-256 hash stored; `Role` ranks; `require_role` |
| `core/logging.py` | JSON logs with a request id; unsafe incoming ids are replaced (header/log injection) |
| `modules/warehouse/` | Customers, products, orders and order lines, all with `tenant_id`; deterministic seed data for Helio and Orbit |
| `modules/insights/` | SQL aggregation in the database, then the scratch trend fit |
| `modules/audit/` | Append-only audit events (hash-chained in Phase 14) |
| `migrations/` | Alembic; `test_migrations_match_models` fails if models and migrations drift |
| `main.py` | `create_app()` factory: tests build an isolated app on in-memory SQLite |

**Key design decisions**

* **Tenant isolation:** every row has `tenant_id`, and every query filters on the principal's
  tenant, with the filter repeated on joined tables as defence in depth. `test_tenant_isolation`
  proves Orbit's key sees only Orbit's orders.
* **401 vs 403:** 401 means "we don't know who you are" (missing or invalid key). 403 means "we
  know you, but you're not allowed" (a viewer calling an analyst endpoint).
* **Liveness vs readiness:** `/health` only says the process is up. `/ready` checks the
  database, so a load balancer stops sending traffic while the DB is down.
* **Aggregate in SQL:** only 24 monthly rows leave the database, not thousands of lines.

## 8. Run it

```bash
make check                                   # 32 tests: scratch maths + API
createdb cognivex_dev                        # local PostgreSQL
export COGNIVEX_DATABASE_URL=postgresql+psycopg:///cognivex_dev
make migrate && make seed                    # prints API keys once; copy an analyst key
make api                                     # open http://127.0.0.1:8000/docs
curl -H "X-API-Key: <analyst key>" localhost:8000/v1/insights/revenue-trend
```

Docker alternative: `docker compose up --build` starts PostgreSQL 16 + pgvector and the API.

## 9. Interview questions

1. Compute the cosine similarity of (1,2,2) and (2,0,1). Why do embeddings use cosine
   rather than Euclidean distance?
2. Why does \(E[x^2]-E[x]^2\) fail for large values? How does Welford fix it?
3. A test is 99% sensitive with a 5% false-positive rate, and 1% of people have the condition.
   What is P(condition | positive)? What does this mean for fraud alerts?
4. With \(f(w)=(w-3)^2\), what happens at learning rates 0.1, 1.0 and 1.5? Derive it.
5. Why subtract `max(x)` inside softmax?
6. Why is set membership O(1) on average but O(n) in the worst case?
7. How does Cognivex guarantee one tenant can't read another's data? Name two layers.
8. Why store only a hash of the API key? Why is SHA-256 fine here but not for passwords?
9. What's the difference between `/health` and `/ready`?
10. Why do we test that Alembic migrations match the ORM models?
