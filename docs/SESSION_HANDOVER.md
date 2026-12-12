# Session Handover

Read this first at the start of every session, together with CLAUDE.md (local),
[LEARNING_PROGRESS.md](LEARNING_PROGRESS.md), [KNOWLEDGE_GAPS.md](KNOWLEDGE_GAPS.md) and
`private/learning/` (`ASSESSMENT_DETAIL.md`, `GAPS_DETAIL.md`).

## Last session: 2026-12-09 → 2026-12-12 — Setup and diagnostic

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
1. Teach **module 0.2, Git and GitHub fundamentals** (gap G13): commits as snapshots, branches as
   pointers, local vs remote, updating `main` before branching, intentional staging,
   conflicts (hands-on: create and resolve a conflict in a scratch repository). Assess, then
   reassess G13.
2. Then **0.3** on `chore/python-workspace-setup`: the learner sets up uv, `pyproject.toml`,
   ruff/mypy/pytest with guidance.
3. Then Phase 01, starting at 1.1 (reassess G01 there).

**Open items / decisions awaiting the learner**
- Free up disk space before Phase 06 (only ~25 GB free).
- Optional: enable branch protection on `main` after CI exists (Phase 01.14).
- Docker Desktop must be running for Phase 01.14.
- Choose a licence.
