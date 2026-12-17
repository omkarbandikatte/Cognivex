# Learning Progress

**Statuses:** Not Started · Learning Theory · Implementing From Scratch · Practical Exercises ·
Production Implementation · Integration and Testing · Under Assessment · Requires Revision ·
Mastered

A module becomes **Mastered** only under the gate in
[MODULE_ACCEPTANCE_CRITERIA.md](MODULE_ACCEPTANCE_CRITERIA.md), including explicit learner
confirmation. This file is public-safe: statuses only. Detailed records are in `private/learning/`.

## Current position

| Field | Value |
|---|---|
| Current phase | 00 — Orientation, tooling and diagnostic |
| Current step | 0.3 Python workspace setup (next) |
| Current branch | `main` (docs PRs merged); no learning branch open |
| Next eligible step | 0.3 on `chore/python-workspace-setup`, then Phase 01 (1.1) |

## Phase 00

| ID | Submodule | Status | Notes |
|---|---|---|---|
| 0.1 | Project documentation and workflow | Mastered (non-learning documentation task) | Docs merged in PR #1 |
| 0.2 | Git and GitHub fundamentals | Requires Revision (deferred) | Daily loop, branching/merging and conflicts practised hands-on. Stash/log/diff and PR/review/.gitignore deferred by learner decision: taught just-in-time when a real task needs them, final 0.2 check before the end of Phase 01. Not mastered. |
| 0.3 | Shell and environment management | Practical Exercises (built) | Learner created the branch, pinned Python, added dev tools; venv/lock-file reasoning reassessed correct; PATH mechanism still partial. Workspace, CI and study site built. |
| 0.4 | Diagnostic assessment | Mastered (complete) | Completed 2026-12-12; see KNOWLEDGE_GAPS |

## Phases 01–16

| Phase | Title | Status |
|---|---|---|
| 01 | Programming, data and mathematical foundations (1.1–1.15) | Built — not yet studied |
| 02 | Data engineering (2.1–2.8) | Built — not yet studied |
| 03 | Classical machine learning (3.1–3.15) | Built — not yet studied |
| 04 | Deep learning (4.1–4.13) | Built — not yet studied |
| 05 | NLP (5.1–5.9) | Built — not yet studied |
| 06 | Transformers and LLMs (6.1–6.14) | Built — not yet studied |
| 07 | Generative AI engineering (7.1–7.9) | Built — not yet studied |
| 08 | RAG (8.1–8.10) | Built — not yet studied |
| 09 | Computer vision and multimodal (9.1–9.10) | Built — not yet studied |
| 10 | Audio and speech (10.1–10.8) | Built — not yet studied |
| 11 | Agentic AI (11.1–11.10) | Built — not yet studied |
| 12 | Reinforcement learning (12.1–12.8) | Built — not yet studied |
| 13 | MLOps and LLMOps (13.1–13.11) | Built — not yet studied |
| 14 | AI security and responsible AI (14.1–14.10) | Built — not yet studied |
| 15 | AI system design and Azure (15.1–15.12) | Built — not yet studied |
| 16 | Capstone and comprehensive examination | Built — exam pending |

Per-submodule rows are added when each phase starts.

## Build mode (from 2026-12-16)

The learner chose to have the whole platform **built first and studied afterwards**. Each phase
is built on its own branch, tested and merged, with study notes in `docs/study/` (also published
as the study site). Statuses for built-but-unstudied phases read **"Built — not yet studied"**.
That's a build status, not a learning status: no module becomes Mastered until the learner passes
its assessment.

## Readiness confirmations

| Module | Date | Confirmed by learner | Gate evidence |
|---|---|---|---|
| — | — | — | — |

## Plan adjustments from the diagnostic

- No Phase 01 submodule is skipped. All foundations are taught in full.
- Maths (1.8–1.13) starts from intuition and worked numeric examples before formal notation.
- Extra practice and reassessment in 1.1 (object model), 1.5 (NumPy), 1.7 (SQL), 3.1/3.3 (evaluation).
- Every exercise requires written reasoning, not just final answers (G14).
- Module 0.2 (Git) is scoped to practical, interview-level use (no internals). After daily loop, branching/merging and conflicts, the learner chose to defer the rest (stash/log/diff, PRs/review/.gitignore) to just-in-time teaching during real tasks, with a final 0.2 check later (2026-12-14).
