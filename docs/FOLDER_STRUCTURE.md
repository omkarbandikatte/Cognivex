# Folder Structure

Target layout. Directories are created **only when the module that needs them starts**. Nothing
here exists yet except `docs/`.

```text
Cognivex/
├── README.md
├── CLAUDE.md                  # Mentor rules (git-ignored by owner's choice; local only)
├── pyproject.toml             # Python workspace root (uv), tool config (ruff, mypy, pytest)
├── uv.lock
├── Makefile                   # make dev | test | lint | typecheck | eval | bench
├── docker-compose.yml         # postgres(+pgvector), redis, api, worker, mlflow
├── .env.example               # Safe example config; real .env is git-ignored
├── .github/
│   └── workflows/             # ci.yml (lint, types, tests), eval.yml, security.yml
├── docs/
│   ├── *.md                   # Permanent documentation (see README)
│   └── adr/                   # Architecture Decision Records
├── apps/
│   ├── api/                   # FastAPI application (modular monolith)
│   │   └── src/cognivex_api/
│   │       ├── main.py
│   │       ├── core/          # config, logging, db, errors, tenancy, security primitives
│   │       └── modules/
│   │           ├── identity/  # api/ service/ domain/ infra/ tests/
│   │           ├── audit/
│   │           ├── ingestion/
│   │           ├── warehouse/
│   │           ├── insights/
│   │           ├── text/
│   │           ├── gateway/
│   │           ├── knowledge/
│   │           ├── vision/
│   │           ├── audio/
│   │           ├── agents/
│   │           ├── decisions/
│   │           ├── mlops/
│   │           └── guard/
│   ├── worker/                # Background job runner (same codebase, separate entrypoint)
│   ├── mcp_server/            # Cognivex MCP server (Phase 11)
│   └── web/                   # Next.js + TypeScript frontend
├── packages/
│   └── cognivex_ml/           # Pure, framework-free ML: scratch implementations + utilities
│       └── src/cognivex_ml/
│           ├── linalg/  optim/  stats/        # Phase 01
│           ├── classical/                     # Phase 03 (ridge, logistic, CART, GBM, kmeans…)
│           ├── autograd/  nn/                 # Phase 04
│           ├── text/                          # Phase 05 (tf-idf, skip-gram)
│           ├── lm/                            # Phase 06 (BPE, attention, GPT, LoRA)
│           ├── retrieval/                     # Phase 08 (BM25, IVF, RRF, eval metrics)
│           ├── vision/  audio/                # Phases 09–10
│           ├── agents/                        # Phase 11 (scratch loop)
│           └── rl/                            # Phase 12
├── pipelines/                 # Data and training pipelines (Prefect/Dagster flows, DVC stages)
├── experiments/               # Educational notebooks/scripts per module (small, reviewed)
│   └── phase-XX-module/
├── evals/                     # Golden datasets (synthetic), eval harnesses, red-team suites
├── benchmarks/                # Latency/throughput/accuracy benchmark scripts
├── reports/                   # Generated eval and benchmark reports (small, text/markdown only)
├── data/                      # Git-ignored; managed by DVC (raw/ interim/ processed/)
├── models/                    # Git-ignored; weights live in MLflow/object storage
├── infra/
│   ├── docker/                # Dockerfiles
│   └── azure/                 # Bicep/Terraform (Phase 15)
├── scripts/                   # Dev utilities (seed data, setup checks)
└── private/                   # Git-ignored: detailed personal learning records
    └── learning/
```

## Conventions

- Python packages use the `src/` layout. Tests sit next to modules or in `tests/` per package.
- Scratch implementations go in `packages/cognivex_ml`. Production wrappers go in `apps/api`
  modules. Every scratch implementation gets a test comparing it with the reference library.
- File names are `snake_case.py`. Branches and docs follow [GIT_WORKFLOW.md](GIT_WORKFLOW.md).
