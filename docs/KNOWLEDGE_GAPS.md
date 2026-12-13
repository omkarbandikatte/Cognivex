# Knowledge Gaps

Each gap stays **Open** until it is independently demonstrated through a fresh reassessment
question, at which point it becomes **Resolved**. Topic-level only (public-safe); detail is in
`private/learning/`.

| ID | Identified | Module | Topic | Severity | Status | Reassessed | Resolved |
|---|---|---|---|---|---|---|---|
| G01 | 2026-12-09 | 1.1 | Python object model: aliasing, mutation vs rebinding, list operations (`append`/`extend`/`+`/`+=`), identity | Medium | Open | Diagnostic (partial) | — |
| G02 | 2026-12-09 | 1.4 | Hash table internals; stating space complexity; precise operation counts | Low | Open | — | — |
| G03 | 2026-12-09 | 1.5 | NumPy: list vs ndarray semantics, articulating broadcasting rules, axis semantics | Medium | Open | Diagnostic (partial) | — |
| G04 | 2026-12-09 | 1.7 | SQL: NULL handling with COALESCE and ordering, GROUP BY mechanism | Medium | Open | Diagnostic (partial) | — |
| G05 | 2026-12-10 | 1.8 | Dot product/cosine geometry, magnitude invariance, sanity-checking against bounds | Medium | Open | Diagnostic (partial) | — |
| G06 | 2026-12-10 | 1.13 | Learning-rate dynamics (overshoot, oscillation, divergence) and their derivation | Medium | Open | Diagnostic (partial) | — |
| G07 | 2026-12-10 | 1.10, 3.3 | Bayes interpretation: precision depends on prevalence | Medium | Open | Diagnostic (partial) | — |
| G08 | 2026-12-11 | 3.1, 3.3 | ML evaluation: majority-class baselines, target leakage, train vs test meaning, metric selection | High | Open | Diagnostic (incorrect) | — |
| G09 | 2026-12-12 | Phase 04 | Deep learning foundations: neuron computation, non-linearity, backpropagation | High | Open | — | — |
| G10 | 2026-12-12 | 5.3, 8.x | Embedding theory; RAG pipeline completeness (parsing, prompt assembly, citations, permissions) | Medium | Open | — | — |
| G11 | 2026-12-12 | 11.x, 14.2 | Agent loop mechanics; indirect prompt injection; defence in depth | Medium | Open | — | — |
| G12 | 2026-12-12 | 13.x | MLOps: serving, versioning, drift, reproducibility records, pickle security | Medium | Open | — | — |
| G13 | 2026-12-12 | 0.2 | Practical Git: conflict causes (same lines) and full resolution steps; fast-forward vs merge-commit wording; stash/log/diff; PRs/review/.gitignore (deferred, just-in-time) | Medium | Partially resolved | Abort/branch-delete reassessed correct (2026-12-14) | Final 0.2 check |
| G14 | 2026-12-09 | all | Habit: showing working and reasoning, not just final answers | Medium | Open | Improving | — |

**Severity:** High (blocks the current module) · Medium (needed later in the phase) · Low (depth).
