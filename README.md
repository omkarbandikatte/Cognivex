# Cognivex

**Enterprise AI Intelligence Platform** — and a mastery-based, hands-on AI Engineering curriculum.

Cognivex is one modular platform that ingests an organisation's structured data, documents,
images, audio and events. It turns them into analysis you can trust: forecasts, classifications,
anomaly alerts, searchable knowledge with citations, document and meeting intelligence, and
agents with human approval. All of it runs with tenant isolation, audit logs and observability.

Every feature is built **from first principles first**, then reimplemented with production
libraries, integrated, tested, evaluated and assessed. The project exists to produce an engineer
who can independently explain, implement, debug, evaluate, optimise, secure and deploy AI systems.

> **Status:** being built phase by phase (build-first, study-later). Study notes live in
> [docs/index.md](docs/index.md) and are published as the Cognivex Study Guide site.

## Quick start

macOS / Linux:

```bash
make install     # uv sync: exact environment from uv.lock (Python 3.12)
make check       # ruff + mypy --strict + pytest
make api         # http://127.0.0.1:8000/docs (after `make migrate` and `make seed`)
make demo        # capstone: every module in one ~1-minute journey
```

Windows (PowerShell):

```powershell
.\scripts\tasks.ps1 install
.\scripts\tasks.ps1 check
.\scripts\tasks.ps1 api
.\scripts\tasks.ps1 demo
```

Full setup, PostgreSQL, Docker, the study site and troubleshooting for every OS:
[docs/RUNNING.md](docs/RUNNING.md).

## Platform capabilities (target)

| Capability | Built in phase |
|---|---|
| Multi-tenant platform core: API, auth, RBAC, audit log | 01, 14 |
| Data ingestion, validation and quality reports | 02 |
| Forecasting, churn, segmentation, anomaly detection, recommendations | 03, 04 |
| Text analytics: ticket routing, sentiment, entities, topics | 05 |
| Own small language model (tokenizer, transformer, fine-tuning) | 06 |
| LLM gateway: routing, fallbacks, structured outputs, cost and caching | 07 |
| Knowledge base: hybrid RAG with citations and permission-aware retrieval | 08 |
| Document and image intelligence: OCR, detection, CLIP search, VLMs | 09 |
| Meeting intelligence: transcription, diarisation, summaries, TTS | 10 |
| Agents: tool use, MCP, memory, approvals, multi-agent workflows | 11 |
| Adaptive decisions: bandits for routing, RL experiments | 12 |
| MLOps/LLMOps: tracking, registry, serving, drift, CI/CD, tracing | 13 |
| AI security and responsible AI | 14 (and throughout) |
| Azure deployment, IaC, scaling and cost control | 15 |

## Documentation

| Document | Purpose |
|---|---|
| [Project overview](docs/PROJECT_OVERVIEW.md) | Vision, users, features, scope |
| [AI Engineering curriculum](docs/AI_ENGINEERING_CURRICULUM.md) | Phases, submodules, outcomes, exercises |
| [Module acceptance criteria](docs/MODULE_ACCEPTANCE_CRITERIA.md) | Measurable completion gates |
| [Learning milestones](docs/LEARNING_MILESTONES.md) | Phase-level milestones and cumulative reviews |
| [Development roadmap](docs/DEVELOPMENT_ROADMAP.md) | Order of work and branch plan |
| [Architecture](docs/ARCHITECTURE.md) | Components, boundaries, data flow |
| [System design](docs/SYSTEM_DESIGN.md) | Non-functional requirements, scaling, reliability |
| [Tech stack](docs/TECH_STACK.md) | Chosen tools, why, and when they are introduced |
| [Folder structure](docs/FOLDER_STRUCTURE.md) | Repository layout |
| [Azure deployment](docs/AZURE_DEPLOYMENT.md) | Cloud target architecture and cost controls |
| [Security](docs/SECURITY.md) | Threat model and controls |
| [Testing strategy](docs/TESTING_STRATEGY.md) | Test pyramid, ML/LLM evaluation, benchmarks |
| [Git workflow](docs/GIT_WORKFLOW.md) | Branching, commits, PRs, merge gate |
| [Learning progress](docs/LEARNING_PROGRESS.md) | Module status tracker |
| [Assessment history](docs/ASSESSMENT_HISTORY.md) | Public-safe assessment summary |
| [Knowledge gaps](docs/KNOWLEDGE_GAPS.md) | Open and resolved gaps |
| [Interview question bank](docs/INTERVIEW_QUESTION_BANK.md) | Question bank by topic |
| [Revision notes](docs/REVISION_NOTES.md) | Condensed notes for revision |
| [Session handover](docs/SESSION_HANDOVER.md) | Exact next step for the next session |

## Principles

- **Local-first, free first.** Runs on a laptop (Apple Silicon or CPU). No paid API or cloud
  resource is used without explicit approval.
- **Modular monolith first.** Services are split out only when there is a measured reason.
- **Measured, not claimed.** Every model and feature ships with tests, evaluation and benchmarks
  that were actually run.
- **Secure by default.** Tenant isolation, least privilege, secrets out of Git, audit everything.

## Licence

Not yet chosen. All rights reserved until a licence is added.
