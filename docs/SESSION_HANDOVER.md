# Session Handover

Read this first at the start of every session, together with CLAUDE.md (local),
[LEARNING_PROGRESS.md](LEARNING_PROGRESS.md), [KNOWLEDGE_GAPS.md](KNOWLEDGE_GAPS.md) and
`private/learning/` (`ASSESSMENT_DETAIL.md`, `GAPS_DETAIL.md`).

## Last session: 2026-12-17 → 2026-12-18 — Full-project verification

Branch `test/full-project-verification`. Details are in [VERIFICATION_REPORT.md](VERIFICATION_REPORT.md).

- Tested: fresh clone, SQLite and PostgreSQL suites, random test order, Schemathesis fuzzing
  (4,323 cases), concurrency, migrations round trip, container, docker compose stack with the
  capstone journey over HTTP, load test, rate limiting and a git-history secret scan.
- Fixed 11 product bugs (each with a regression test) and 5 order-dependent tests.
- Added a CI job that runs migrations and the API suite on PostgreSQL.
- Not verified: `scripts/tasks.ps1` on Windows (no PowerShell available); Azure is not deployed.
- New open finding: churn scoring is CPU-bound (p50 ~940 ms at 10 concurrent users in a laptop
  VM). Batch scoring and caching are recommended but not built.

## Earlier session: 2026-12-14 → 2026-12-17 — Build mode: Phases 01–16 built

At the learner's request, every phase was **built ahead of study** ("create the entire project ...
I will learn it later"). Each phase has its own branch, Conventional Commits without AI
attribution, a merged PR (#4–#21) with passing CI, study notes in `docs/study/` and the published
study site.

**State**
- All 16 phases are built and merged. `LEARNING_PROGRESS.md` marks phases 01–15 **"Built — not yet
  studied"** and Phase 16 **"Built — exam pending"**. **Nothing is mastered**: no learning gate
  has been passed for phases 01–16.
- Checks: `make check` → ruff and mypy --strict clean, 246 tests pass, including the capstone
  journey (61/61 steps) and the Azure policy tests.
- Container image builds and runs: about 11 s startup, non-root, about 300 MiB. The first build is
  slow on this Mac's Docker VM (about 50 min, all downloads); cached rebuilds are fast.
- **Azure: nothing deployed, $0 spent.** Bicep templates are compiled and policy-tested only.
  Deploying needs the learner's explicit cost approval and one-time OIDC setup (see
  AZURE_DEPLOYMENT.md §9).
- Windows: `scripts/tasks.ps1` and `docs/RUNNING.md`. The PowerShell script hasn't been run on a
  real Windows machine yet.

**Known open findings (honest list)**
- Churn model fairness: equal-opportunity difference 0.87 across regions (Phase 14).
- Injection detector catches about 50% of novel attacks; it's one layer only (Phase 14).
- Vision model: PGD at ε = 0.02 drops accuracy to about 0.26; no defence deployed (Phase 14).
- Sentiment rates "Furious." as neutral (Phase 05); capstone debugging task D4.
- No cross-encoder reranker in RAG (Phase 08).
- Streaming GenAI output isn't guarded; the rate limiter and model cache are per process.

**Exact next eligible step**
1. Begin studying from **Phase 01** in order, using the study notes, with the full mandatory
   learning cycle (theory, from scratch, exercises, review, assessment). Built code is the
   reference implementation, not a substitute for the learner's own.
2. Git (Module 0.2) is still deferred: teach it just-in-time, or at the end.
3. Phase 16's comprehensive exam, unassisted tasks (U1–U6), debugging tasks (D1–D5) and
   architecture defence happen only after phases 01–15 are studied and assessed.

## Earlier session: 2026-12-13 → 2026-12-14 — Module 0.2 (Git, practical)

- Hands-on in a scratch repo: daily loop, branching, fast-forward vs merge commit, `-d`/`-D`,
  creating and resolving a merge conflict, `git merge --abort`.
- Learner narrowed Git to interview-level practice, then deferred the remainder (see step 1).

## Earliest session: 2026-12-09 → 2026-12-12 — Setup and diagnostic

**Done**
- Environment inspected (see [TECH_STACK.md §1](TECH_STACK.md)).
- PR #1 merged: all permanent documentation and learning-state files.
- Initial diagnostic complete: 13 areas plus reassessment questions. 14 topic-level gaps are
  recorded (G01–G14). Verbatim answers and corrections are in `private/learning/`.
- This PR: diagnostic results recorded in the learning-state docs.

**State**
- Branch: `main` after this PR merges. No learning branch is open.
- No application code exists. No paid resources were used.

**Exact next eligible step**
1. Module 0.2 (Git) is **deferred, not mastered**: daily loop, branching/merging and conflicts
   were practised. By learner decision, stash/log/diff and PRs/review/.gitignore are taught
   just-in-time when a real task needs them or the learner gets stuck; final 0.2 check (G13)
   before Phase 01 ends.
2. Next: **0.3** on `chore/python-workspace-setup`: the learner sets up uv, `pyproject.toml`,
   ruff/mypy/pytest with guidance.
3. Then Phase 01, starting at 1.1 (reassess G01 there).

**Open items / decisions awaiting the learner**
- Free up disk space before Phase 06 (only ~25 GB free).
- Optional: enable branch protection on `main` after CI exists (Phase 01.14).
- Docker Desktop must be running for Phase 01.14.
- Choose a licence.
