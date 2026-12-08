# Module Acceptance Criteria

A learning module is **Mastered** only when **every** item in the universal gate and the
module-specific criteria are satisfied, **and** you explicitly confirm readiness. Self-reported
confidence alone is never enough.

## 1. Universal gate (applies to every submodule)

| # | Criterion | Evidence |
|---|---|---|
| U1 | Every listed outcome has been demonstrated in your own words or code | Assessment record |
| U2 | Theory: can explain the intuition, the maths/derivation and the assumptions and limitations unaided | Assessment answers classified *correct* |
| U3 | From-scratch implementation (where specified) written by you, passing tests | Tests in repo; commit authorship |
| U4 | Independent exercises completed satisfactorily (hints used are recorded) | Exercise log |
| U5 | Code review issues raised were understood and fixed by you | Review notes |
| U6 | Production implementation integrated, with typed interfaces and error handling | PR diff |
| U7 | Tests pass: unit and integration; lint (`ruff`), format, types (`mypy`) clean | CI and local run output |
| U8 | Evaluation/benchmarks **actually run**; metrics compared against a baseline; limitations written | Eval report in `reports/` or PR |
| U9 | Security review for the module completed (T-SEC checklist in [SECURITY.md](SECURITY.md)) | Checklist in PR |
| U10 | Every recorded knowledge gap re-assessed with a *fresh* question and answered correctly | KNOWLEDGE_GAPS.md shows *Resolved* |
| U11 | Post-implementation walkthrough delivered; docs and learning state updated | Docs diff |
| U12 | You explicitly confirm readiness to proceed | Recorded in LEARNING_PROGRESS.md |

Assessment answers are classified **correct / partially correct / incorrect / insufficient**.
Only answers classified *correct*, given without being shown the answer first, count as
evidence. Repeating an answer that was supplied does not count.

## 2. Phase-level gates

At the end of each phase:

- A cumulative revision covering this phase and earlier ones.
- A mixed practical problem set.
- An **unassisted coding challenge** (no hints; timed when appropriate).
- A **mock interview** that includes system design questions.
- Any forgotten earlier concept is reopened and must be re-mastered.

## 3. Module-specific criteria

Numbers are minimum bars on the stated datasets. When a bar proves unrealistic for the hardware,
it is changed **only** with a documented, measured justification, never silently.

### Phase 00
- 0.2: create a branch, commit, push, open a PR and resolve a staged merge conflict, all unaided.
- 0.3: recreate the Python environment from the lockfile on a clean checkout; explain each step.
- 0.4: diagnostic complete; gaps recorded; Phase 01 plan adjusted.

### Phase 01
- 1.1: predict 8 of 10 Python semantics puzzles correctly, and explain every miss afterwards.
- 1.2: the domain module passes `mypy --strict` with no `# type: ignore`.
- 1.3: a test suite includes at least one property-based test; a seeded bug is found with a debugger, and you narrate the steps.
- 1.4: LRU cache with O(1) get/put, with tests; correct complexity analysis for 5 given functions.
- 1.5: vectorised pairwise distances are ≥10× faster than the loop version (measured), with results matching to 1e-9.
- 1.6: 10 analytical pandas tasks are correct against hidden expected outputs.
- 1.7: 10 SQL tasks correct; one query improved with an index, with before and after `EXPLAIN ANALYZE` recorded; all application queries are parameterised.
- 1.8–1.11: hand derivations (projection, MLE, Bayes, bootstrap CI) are correct; scratch code is checked against NumPy/SciPy.
- 1.12: the stable softmax handles inputs of ±1000 with no NaN/inf, and a test shows the naive version failing.
- 1.13: GD and the normal equation agree to 1e-4; you can explain the loss curves for three learning rates.
- 1.14: the API runs in Docker Compose; CI (lint, types, tests) is green; integration tests use a real Postgres; ≥80% line coverage on domain code.

### Phase 02
- Ingestion is idempotent: re-running a load produces no duplicates (tested).
- Validation: invalid rows are quarantined with reasons; tests cover each rule.
- Feature pipeline: a point-in-time correctness test proves no future data is used.
- Streaming simulator: windowed aggregates are correct with late events, tested against a batch recomputation.
- A dataset version can be reproduced from DVC with an identical hash.
- T-SEC: upload limits, file-type checks and CSV injection neutralisation are tested.

### Phase 03
- Every model is compared with a naive baseline under the correct CV scheme; the leakage review is documented.
- Scratch implementations (ridge, logistic, CART, GBM, KNN, NB, k-means, PCA, MF) match scikit-learn (or a reference) within the stated tolerances on fixed seeds.
- Churn: PR-AUC is reported with a 95% bootstrap CI; calibration ECE is reported before and after calibration.
- Forecast: the rolling-origin backtest beats seasonal-naive on MASE, or the failure is analysed.
- Recommender: NDCG@10 is reported against a popularity baseline.
- Explanations: SHAP summaries are produced and their limitations stated.

### Phase 04
- The scratch autograd engine passes gradient checks (relative error < 1e-6) on at least 5 operations.
- A NumPy MLP reaches the specified accuracy on a toy dataset.
- PyTorch training scripts are deterministic on CPU with fixed seeds; "overfit one batch" sanity checks are included.
- The scratch convolution matches `torch.nn.functional.conv2d` to 1e-5.
- The transfer-learning classifier beats the scratch CNN on the document-type dataset (reported with a CI).
- Autoencoder anomaly detection is compared with isolation forest (Phase 03) on the same split.

### Phase 05
- Scratch TF-IDF matches scikit-learn to 1e-6.
- The ticket-routing baseline is beaten by the fine-tuned BERT; macro-F1 is reported for both.
- NER: entity-level F1 is reported; an error analysis covers 20 failures.
- Topic model coherence is reported, plus a human-readable topic summary.

### Phase 06
- The BPE tokenizer round-trips arbitrary UTF-8 (property test).
- Scratch attention matches `torch.nn.functional.scaled_dot_product_attention` to 1e-5.
- The tiny GPT's validation perplexity decreases monotonically over the baseline run; samples are shown.
- KV cache: generation speedup is measured and explained.
- LoRA fine-tune: the task metric improves over the base model on a held-out set; memory and time are reported.
- Quantisation: a size/latency/quality table is produced for at least two precisions.

### Phase 07
- The gateway supports at least two providers (local by default), with a fallback tested by fault injection.
- Structured output: the validity rate is measured over ≥100 calls, and the repair loop improves it.
- Streaming works end to end, with a cancellation test.
- Cache hit rate and cost/token accounting are verified by tests.
- The eval harness gives regression results for prompt changes; the LLM-judge's agreement with human labels is measured.

### Phase 08
- Recall@k and MRR are reported for BM25, dense and hybrid retrieval, with and without reranking.
- Faithfulness and answer relevance are measured on a golden set of ≥50 questions.
- **Permission tests:** zero cross-tenant or unauthorised-document leakage across an adversarial test suite (hard requirement).
- Citations point to the correct chunks in ≥ the agreed percentage of cases (measured).

### Phase 09
- Scratch NMS and IoU match a reference implementation.
- Detection mAP and segmentation IoU are reported on held-out data.
- The OCR field-extraction accuracy per field is reported, with a validation-rule pass rate.
- CLIP zero-shot accuracy and image search recall@k are reported.

### Phase 10
- Scratch DFT matches `np.fft.fft` to 1e-8; the mel filterbank is checked against librosa.
- The WER of a scratch implementation equals a reference library's on test cases.
- The ASR pipeline's WER is reported on a held-out set; diarisation DER is reported.
- Streaming latency is measured (time to first token and real-time factor).

### Phase 11
- The scratch agent loop enforces step and cost budgets (tested).
- Side-effecting tools **cannot** run without approval (tested, including injection attempts).
- Checkpoint and resume after a simulated crash works (tested).
- The MCP server is usable from an MCP client, with per-tenant scoping enforced.
- The agent eval suite reports task success, cost and latency per task.

### Phase 12
- Value iteration converges to the known optimal policy on a gridworld.
- The bandit's regret curve beats ε-greedy, or the difference is analysed; offline IPS evaluation is implemented.
- DQN solves CartPole (average return ≥ 475 over 100 episodes) or a documented hardware limit is shown.
- The PPO objective is implemented, with a clipping unit test.

### Phase 13
- Every training run is tracked (parameters, metrics, artefacts, data version, git SHA).
- Models are promoted via the registry with an eval gate in CI.
- Drift is detected on a synthetic shift scenario; retraining is triggered and evaluated.
- A load test reports p50/p95/p99 latency and throughput for the main endpoints.
- Traces span the API → gateway → retrieval → model calls.

### Phase 14
- A red-team suite (prompt injection, jailbreaks, data exfiltration) runs in CI with a tracked pass rate.
- FGSM/PGD are implemented, with robustness curves.
- PII redaction precision/recall is measured.
- A fairness report covers at least one model across a protected attribute (synthetic).
- Postgres RLS tenant isolation is proven by tests; audit logs are tamper-evident (hash chain test).

### Phase 15
- IaC deploys a full environment from scratch (once approved), and teardown is verified.
- Secrets come only from Key Vault via managed identity; nothing secret is in images or environment files.
- Budget alerts are configured before any resource is created.
- A design document for scaling to 100× load includes a cost estimate.

### Phase 16
- The comprehensive exam, unassisted tasks and architecture defence are passed; revision is completed for every weak area.

## 4. Non-learning tasks

Documentation, maintenance and infrastructure tasks need review, passing checks and updated
docs. They do not need a learning assessment.
