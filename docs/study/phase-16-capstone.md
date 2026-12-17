# Phase 16: Capstone and comprehensive examination

**What was built:** `cognivex demo`, a scripted Helio Logistics journey through **all 14 modules**,
driven through the real API in 61 steps. It runs in-process against a throwaway database and model
folder:

* the same routing, API-key auth, roles, tenant isolation, audit chain and validation as a deployed
  server
* nothing mocked

An end-to-end acceptance test (`apps/api/tests/test_capstone_journey.py`) runs it in CI on every
pull request.

Latest output: [capstone journey report](capstone-journey-report.md).

**What is yours to do:** the comprehensive exam, the unassisted tasks and the architecture defence
below. Phase 16 is **not mastered** until you've done them. Per the course rules, the answers
aren't written here: you attempt each one first, then we review it together.

---

## 1. Run it

| macOS / Linux | Windows (PowerShell) |
|---|---|
| `uv run cognivex demo` | `.\scripts\tasks.ps1 demo` |
| `uv run cognivex demo --report journey.md` | `uv run cognivex demo --report journey.md` |
| `uv run cognivex demo --full` (bigger training budgets, slower) | same |

The exit code is 0 only if every step returned the status it should (for example, 403 when it
*should* be refused).

## 2. The story, chapter by chapter

| # | Chapter | What Helio does | Phase |
|---|---|---|---|
| 1 | Platform | Health, readiness; a request without a key is rejected | 00–01 |
| 2 | Data | Uploads an order CSV: validated, PII-masked, deduplicated; point-in-time features | 02 |
| 3 | Classical ML | Revenue trend, churn model, risk scores, segments, anomalies, forecast, recommendations | 03 |
| 4 | Deep learning | Demand LSTM, autoencoder order anomalies | 04 |
| 5 | NLP | Ticket router: category, sentiment, entities, masking, topics | 05 |
| 6 | Transformers | Pretrains a tiny decoder-only LM and samples from it | 06 |
| 7 | GenAI | Summary through the gateway and output guard; structured extraction; token budget | 07 |
| 8 | RAG | Hybrid search, cited answers, **a poisoned document blocked before the model**, retrieval eval | 08, 14 |
| 9 | Vision | Transfer-learned defect inspector on a dented and a good part; OCR | 09 |
| 10 | Audio | Keyword model; TTS then ASR round trip | 10 |
| 11 | Agents | Escalation waits for approval; another person approves; **the requester can't approve their own**; injected goal refused; MCP | 11, 14 |
| 12 | RL | Bandit experiment; regret simulation; inventory agents vs the optimal policy | 12 |
| 13 | MLOps | Register and promote churn; registry; drift at two dates; ONNX export; metrics | 13 |
| 14 | Security | Injection scan; role and tenant refusals; fairness audit; adversarial robustness; audit chain verified | 14 |

## 3. What the run shows, read critically

From the 2026-12-17 run in the report. Building the journey surfaced several of these findings.

* **"Passing" is not "correct".** The first version of the journey had 56/56 passing steps, yet:
  * One step's label claimed a test that didn't happen ("Requester cannot approve own run" was
    actually a *different* admin approving).
  * The model registry was empty: Phase 13 registration is deliberate, not automatic.
  * Five highlights read the wrong response keys.

  Status codes alone would have hidden all of it. Reading the content is part of testing.
* **A too-small demo budget produced a useless model.** With "quick" vision settings the inspector
  trained to 50% accuracy, which is chance. The demo now uses the test-suite budget. The same
  happened to PPO: 10 iterations recommended ordering 0 units against an optimal 10. At 60
  iterations it orders 12 against an optimal 10.
* **Drift depends on the date you ask about.**
  * At the end of the training window, PSI is 0 and the recommendation is "ok".
  * Today (December 2026), every feature has drifted and the recommendation is "retrain", because
    the 2025 demo data has gone stale and every customer looks inactive.

  Both answers are right. Which one you want depends on the question.
* **Sentiment says "neutral" for a ticket ending "Furious."** That's a real limitation of the
  Phase 05 lexicon and TF-IDF model, which hasn't seen that word as negative. It's a good debugging
  exercise (task D4 below).
* **The fairness gap from Phase 14 is still open:** the equal-opportunity difference across regions
  is 0.87.
* **Separation of duties works through the API:** an admin approving their own escalation gets 403.
* **The injection defences hold end to end:**
  * the poisoned "Returns addendum" is listed in `blocked_sources`
  * the injected agent goal's operations step is `blocked_injection`
  * the audit chain verifies over every event the journey wrote

## 4. Architecture, end to end (rehearse this out loud)

Follow one request, `POST /v1/rag/answer` as a viewer:

1. **ASGI:** uvicorn hands the request to FastAPI. Middleware runs first:
   1. security headers
   2. request context (request id, timing, metrics, Server-Timing)
2. **Auth:** `get_principal` hashes the `X-API-Key`, looks it up, applies the per-key token bucket,
   and returns a `Principal(tenant_id, key_id, role)`. `require_role` enforces viewer, analyst or
   admin.
3. **Tenant scope:** every query filters by `principal.tenant_id`. The RAG index cache is keyed by
   tenant, and retrieval filters chunks by `min_role`.
4. **Retrieval:** BM25 plus dense vectors, fused with reciprocal rank fusion. There's **no
   cross-encoder reranker**; that's a known gap and a good extension.
5. **Injection filter:** flagged chunks are dropped and reported in `blocked_sources`.
6. **Generation:** the gateway calls the provider chosen by routing, through:
   * the cache
   * the budget
   * `wrap_untrusted`
   * the system guard plus canary
7. **Output guard:** canary, secret and PII checks. Citations are checked against the retrieved
   chunks.
8. **Audit and telemetry:**
   * an HMAC-chained audit event (when the action needs one)
   * metrics per route template
   * a trace span

**Deployment** (Phase 15):

* one container app, scaling from 0 to 3 replicas
* PostgreSQL with Entra-only auth
* the signing key in Key Vault through a managed identity
* models on Azure Files
* logs capped at 0.1 GB/day

**What breaks first at scale**, and the fix for each:

* the in-memory rate limiter and model cache: Redis
* migrations on start-up: a migration job
* training inside the API: Container Apps Jobs plus a queue
* the public database endpoint: a private endpoint

## 5. Comprehensive exam: written and oral

One question at a time, out loud or written, **without notes**. Each one gets classified as correct,
partial, incorrect or insufficient, then retaught and reassessed until mastered.

**Foundations (Phases 01–02)**

1. Derive the gradient of mean squared error for linear regression and write one gradient-descent
   step in NumPy without a loop.
2. Why can softmax overflow, and what single line fixes it? Prove the fix doesn't change the output.
3. What is data leakage? Give two leaks a point-in-time feature store prevents.
4. Why does the ingestion pipeline deduplicate *before* validating totals?

**Classical ML and deep learning (Phases 03–04)**

5. Your churn model has ROC AUC 0.90 but terrible calibration. Who is hurt and how do you fix it?
6. Explain the bias–variance trade-off using gradient boosting's learning rate and number of trees.
7. Backpropagate by hand through one LSTM gate. Why do LSTMs suffer less from vanishing gradients
   than plain RNNs?
8. What does an autoencoder's reconstruction error measure, and when does it fail as an anomaly
   score?

**NLP, transformers and GenAI (Phases 05–07)**

9. Walk through BPE training on "low lower lowest" for three merges.
10. Derive scaled dot-product attention. Why divide by √d_k? What does the causal mask do to the
    matrix?
11. What exactly does a KV cache store, how much memory does it need, and why does it speed up
    generation?
12. LoRA: write the weight update and count trainable parameters for a 4096×4096 layer at rank 8.
13. A structured-output call returns invalid JSON 3% of the time. Design the handling.

**RAG, vision and audio (Phases 08–10)**

14. Compare BM25 and dense retrieval. When does each win? How does reciprocal rank fusion combine
    them?
15. Recall@5 is 0.95 but answers are often wrong. List the possible causes, in the order you'd
    investigate.
16. Why does transfer learning work for the defect inspector? Which layers do you freeze, and why?
17. Compute the frequency resolution of a 25 ms frame at 16 kHz. What does a mel filterbank do?

**Agents, RL and MLOps (Phases 11–13)**

18. Why are checkpoints and idempotent tools both needed for a retrying agent?
19. Write the Q-learning update. Why does DQN need a target network and a replay buffer?
20. PSI on the prediction distribution is 0.4 but accuracy is unchanged. What do you do?
21. Explain the registry's partial unique index and what bug it prevents.

**Security and Azure (Phases 14–15)**: see the interview questions at the end of each phase's notes,
answered unassisted.

## 6. Unassisted implementation tasks (timed, no AI help)

Each task has acceptance criteria. You write the code and the tests; we review them together.

| # | Task | Time | Acceptance |
|---|---|---|---|
| U1 | Logistic regression with L2 from scratch in NumPy, gradient-checked | 45 min | Gradient check error < 1e-6; matches scikit-learn accuracy within 1% |
| U2 | Multi-head causal self-attention from scratch in PyTorch | 60 min | Matches `nn.MultiheadAttention` output with a causal mask to 1e-5 |
| U3 | BM25 scorer plus reciprocal rank fusion over two ranked lists | 45 min | Ranks the Phase 08 eval set with recall@3 ≥ 0.8 |
| U4 | A token bucket with a fake clock | 30 min | Burst, refill and wait time are tested at the boundaries |
| U5 | PSI with quantile bins and epsilon smoothing | 30 min | Matches `cognivex_ml.mlops.psi` on three distributions |
| U6 | A new API endpoint `GET /v1/insights/top-products?k=` with roles, tenant scope, audit and tests | 60 min | 4 tests: happy path, wrong role (403), other tenant isolated, k validated (422) |

## 7. Debugging tasks (real bugs from building Cognivex)

When you start one, we recreate the bug on a practice branch. Find the cause and fix it without hints first.

* **D1:** a membership-inference AUC of 0.33 on identical losses. *(Phase 14)*
* **D2:** a container that crashes on start only when run standalone. *(Phase 15)*
* **D3:** a flaky RL test that fails about 28% of the time. *(Phase 12/13)*
* **D4:** "Furious." scores as neutral sentiment. Explain it, and propose and test a fix.
  *(Phase 05, open)*
* **D5:** an evaluation that reported 98% injection recall. Find the leak. *(Phase 14)*

## 8. Architecture defence (mock panel)

Present Cognivex in 10 minutes, then answer adversarial questions:

1. "Why not microservices from day one?"
2. "Your rate limiter is per process. Show me the attack."
3. "A tenant's data leaks into another tenant's RAG answer. Where are the three places it could
   happen, and what test proves each is closed?"
4. "The LLM provider is down for 2 hours. What does each endpoint do?"
5. "You have $50/month on Azure. Defend every line of the bill, and say what you'd cut."
6. "A regulator asks why customer X was flagged high churn risk. Walk me through what you can show."
7. "Your agent approved a refund it shouldn't have. Reconstruct what happened from the audit
   chain."

## 9. Cumulative revision plan

Order of revision, weakest-risk first, based on what the build showed was subtle:

1. Evaluation hygiene: leakage, held-out sets, honest metrics (Phases 03, 08, 14)
2. Gradients and backpropagation by hand (Phases 01, 04)
3. Attention and the KV cache (Phase 06)
4. Retrieval and RAG failure analysis (Phase 08)
5. Identity, secrets and tenancy (Phases 14, 15)

The Git module, deferred at your request, is taught here or whenever a task needs it.
