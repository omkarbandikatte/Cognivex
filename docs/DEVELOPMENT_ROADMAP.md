# Development Roadmap

The order is mastery-gated, not date-gated: a phase starts only when the previous gate passes
(see [MODULE_ACCEPTANCE_CRITERIA.md](MODULE_ACCEPTANCE_CRITERIA.md)). There are no deadlines.

## Branch plan

| Step | Branch | Deliverable |
|---|---|---|
| 0.1 | `docs/initial-project-setup` | All permanent documentation (this PR) |
| 0.2–0.4 | (no code branch) | Git/env fundamentals assessment, diagnostic recorded in docs |
| 0.3 | `chore/python-workspace-setup` | `pyproject.toml`, uv lockfile, ruff/mypy/pytest config, Makefile, CI skeleton |
| 1.1–1.4 | `feat/phase-01-python-foundations` | Exercises and tests in `experiments/` and `packages/cognivex_ml` |
| 1.5–1.6 | `feat/phase-01-numpy-pandas` | Vectorisation and pandas exercises |
| 1.7 | `feat/phase-01-sql-postgres` | Helio schema, migrations, query exercises |
| 1.8–1.13 | `feat/phase-01-math-foundations` | Scratch linalg/stats/optim with tests |
| 1.14 | `feat/phase-01-platform-core` | FastAPI core, Docker Compose, CI, revenue-trend endpoint |
| 2.x | `feat/phase-02-<module>` | Ingestion, validation, features, pipelines, streaming |
| 3.x | `feat/phase-03-<module>` | Insights models and endpoints |
| … | `feat/phase-NN-<module>` | One branch per independent module |
| 15.x | `infra/azure-<component>` | IaC; **deployment only after cost approval** |

Branch granularity can be adjusted when a module is too small or too large. The rule is one
independent, reviewable unit of learning per branch and per PR.

## Milestones

| Milestone | Contents | Exit condition |
|---|---|---|
| M0 Foundations ready | Docs merged, diagnostic done, workspace set up | Phase 00 gate |
| M1 Platform core | Typed API, DB, CI, first scratch model served | Phase 01 gate |
| M2 Data platform | Validated ingestion, features, streaming sim | Phase 02 gate |
| M3 Insights | Classical ML suite with explanations | Phase 03 gate |
| M4 Neural | DL models from scratch and in PyTorch | Phase 04 gate |
| M5 Language | NLP suite, tiny GPT, fine-tuned SLM | Phases 05–06 gates |
| M6 GenAI platform | Gateway, RAG knowledge base | Phases 07–08 gates |
| M7 Multimodal | Vision and audio intelligence | Phases 09–10 gates |
| M8 Autonomy | Agents, MCP, bandit routing | Phases 11–12 gates |
| M9 Production | MLOps, security hardening, Azure-ready | Phases 13–15 gates |
| M10 Capstone | Integrated demo, comprehensive exam, architecture defence | Phase 16 gate |

## Threaded work (starts early)

| Thread | First appears | Deepened in |
|---|---|---|
| CI (lint, types, tests) | 1.14 | 13.9 |
| Docker Compose | 1.14 | 15.7 |
| Experiment tracking | 3.1 | 13.1 |
| Data versioning | 2.8 | 13.2 |
| Auth/RBAC/tenancy | 1.14 (tenant context) | 14.8 |
| Audit log | 1.14 (stub) | 14.9 |
| Tracing | 7.x | 13.8, 13.11 |

## Approval checkpoints (cost or irreversible actions)

- Any paid LLM API usage (Phase 07+): budget, provider and key handling must be approved.
- Any dataset or model download over ~1 GB (disk constraint).
- Any Azure resource (Phase 15): budget, region and teardown plan must be approved.
- Repository visibility, branch protection and licence choice.
