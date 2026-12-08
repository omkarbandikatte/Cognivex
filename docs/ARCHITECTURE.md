# Architecture

## 1. Style: local-first modular monolith

Cognivex starts as **one deployable backend** (FastAPI) made of **strictly bounded modules**,
plus a web frontend and a background worker that runs the same codebase. Modules talk to each
other through explicit Python interfaces (service classes and Pydantic contracts), never through
each other's tables or internals.

**Why a monolith first?**

- One process, one database and one deployment: the lowest operational cost while learning.
- Refactoring across module boundaries is cheap until the boundaries stabilise.
- Clear module seams let us extract a service later, when there is a *measured* need (for
  example, GPU inference that scales independently, or a long-running audio pipeline).

**Rule for extracting a service:** extraction needs a written ADR showing a requirement the
monolith cannot meet: independent scaling, different hardware, fault isolation, a security
boundary, or team ownership.

## 2. Context diagram

```mermaid
flowchart LR
    user[Users: analysts, managers, admins] --> web[Web app - Next.js]
    mcpc[MCP clients / IDEs] --> mcp[Cognivex MCP server]
    web --> api[Cognivex API - FastAPI modular monolith]
    mcp --> api
    api --> pg[(PostgreSQL + pgvector)]
    api --> obj[(Object storage: local FS / MinIO / Azure Blob)]
    api --> cache[(Redis: cache, rate limits, streams, task queue)]
    worker[Worker - same codebase] --> pg
    worker --> obj
    worker --> cache
    api --> gw[LLM gateway module]
    gw --> local[Local models: Ollama / MLX / llama.cpp]
    gw -. approved only .-> paid[Paid LLM APIs]
    api --> mlflow[MLflow tracking and registry]
    api --> otel[OpenTelemetry → traces, metrics, logs]
```

## 3. Modules (bounded contexts)

| Module | Responsibility | Phase |
|---|---|---|
| `core` | Config, logging, errors, DB session, tenancy context, auth primitives | 01 |
| `identity` | Tenants, users, roles, permissions, API keys | 01, 14 |
| `audit` | Append-only, hash-chained audit log | 14 (stub in 01) |
| `ingestion` | Uploads, connectors, validation, quarantine, lineage | 02 |
| `warehouse` | Curated analytical tables, feature computation | 02 |
| `insights` | Classical ML: forecasts, churn, segments, anomalies, recommendations | 03 |
| `neural` | Deep learning models and training jobs | 04 |
| `text` | NLP: routing, sentiment, NER, topics | 05 |
| `lm` | Scratch tokenizer and transformer; fine-tuned SLM adapters | 06 |
| `gateway` | LLM provider abstraction, routing, fallback, caching, budgets | 07 |
| `knowledge` | Document parsing, chunking, embeddings, hybrid retrieval, cited answers | 08 |
| `vision` | OCR, detection, segmentation, CLIP search, VLM | 09 |
| `audio` | VAD, ASR, diarisation, TTS, streaming | 10 |
| `agents` | Agent runtime, tools, memory, approvals, checkpoints, MCP | 11 |
| `decisions` | Bandits and RL policies | 12 |
| `mlops` | Registry integration, model loading, drift, evaluation jobs | 13 |
| `guard` | Guardrails, PII redaction, injection detection, red-team harness | 14 |

### Module rules

1. Each module has `api/` (routes), `service/` (use cases), `domain/` (pure logic and models),
   `infra/` (DB and external adapters) and `tests/`.
2. Dependencies point inwards: `api → service → domain`; `infra` implements interfaces declared
   in `domain`/`service`.
3. Cross-module calls go only through a module's public `service` interface.
4. Every data access is tenant-scoped (a tenancy context plus Postgres row-level security from
   Phase 14; application-level filters from Phase 01).
5. Pure ML/maths code (the `scratch` implementations) lives in a separate library package,
   `cognivex_ml`, with no web or DB dependencies, so it stays testable and reusable.

## 4. Key data flows

### 4.1 Structured data → insight
`upload → ingestion (validate, quarantine) → warehouse tables → feature pipeline → model
(training job, tracked in MLflow) → registry → insights service → API response (with
explanation)`.

### 4.2 Document → cited answer
`upload → object storage → parse (OCR fallback) → chunk → embed → pgvector + full-text index
(with ACL metadata) → query → permission filter → hybrid retrieve → rerank → gateway (grounded
prompt) → answer with citations → faithfulness check → audit log`.

### 4.3 Meeting → summary
`audio upload/stream → VAD → ASR → diarisation → transcript store → gateway summary and action
items (structured output) → optional TTS`.

### 4.4 Agent task
`request → agent runtime (plan) → tool calls (scoped, validated) → [approval gate for side
effects] → checkpoints → result → audit log + trace`.

## 5. Cross-cutting concerns

| Concern | Approach |
|---|---|
| Configuration | `pydantic-settings`, environment variables, `.env.example` only in Git |
| Errors | Typed domain errors → RFC 9457 problem+json responses |
| Observability | Structured JSON logs, OpenTelemetry traces and metrics, request IDs |
| Async work | Worker processes consume a Redis-backed queue (Phase 02+); Azure queue later |
| Model artefacts | MLflow registry; weights in object storage, never in Git |
| Security | See [SECURITY.md](SECURITY.md) |

## 6. Architecture decision records

ADRs live in `docs/adr/NNNN-title.md` (created when the first decision is made in Phase 01).
Planned early ADRs: monolith vs services; pgvector vs a dedicated vector DB; the task queue
choice; the local LLM runtime; the ORM approach.
