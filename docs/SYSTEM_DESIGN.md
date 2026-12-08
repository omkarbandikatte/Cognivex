# System Design

This document records the non-functional requirements and the scaling, reliability and data
design of Cognivex. It is updated as each phase adds load-bearing components.

## 1. Non-functional requirements (initial targets, local)

| Attribute | Target | How verified |
|---|---|---|
| API latency (non-LLM endpoints) | p95 < 200 ms locally | Load test (Phase 13) |
| RAG answer latency (local SLM) | Time to first token < 3 s; full answer < 20 s on M2 | Benchmark (Phase 08) |
| Retrieval latency | p95 < 150 ms at 100k chunks | Benchmark (Phase 08) |
| Availability | Best effort locally; 99.5% target on Azure (single region) | Monitoring (Phase 15) |
| Tenant isolation | Zero cross-tenant reads | Adversarial tests (Phases 08, 14) |
| Reproducibility | Any reported metric reproducible from git SHA + data version + seed | MLflow records |
| Cost | $0 locally; cloud budget agreed explicitly before provisioning | Budget alerts |

## 2. Workload characterisation

| Workload | Type | Pattern |
|---|---|---|
| CRUD and analytics API | Online, I/O-bound | Synchronous HTTP |
| Model inference (classical) | Online, CPU-light | In-process |
| LLM generation | Online, long-running, memory-heavy | Streaming (SSE) via gateway |
| Embedding and indexing | Batch, CPU/GPU-heavy | Background worker |
| Training | Batch, compute-heavy | Offline jobs; on-demand cloud compute only if approved |
| Audio/vision pipelines | Batch or streaming, heavy | Worker queue; WebSocket for streaming |

## 3. Data design

- **PostgreSQL** is the system of record: relational data, `pgvector` embeddings and full-text
  search. One database for consistency and simplicity, partitioned by tenant ID in every table.
- **Object storage** holds raw uploads, documents, audio, images and model artefacts.
- **Redis** (introduced when needed) handles caching, rate limiting, queues and streams.
- **Analytical copies** use DuckDB/Parquet for heavy offline analysis.

### Why pgvector before a dedicated vector DB
One system means transactional consistency between documents, ACLs and embeddings, and
row-level security for tenants. HNSW in pgvector performs well up to millions of vectors. We
re-evaluate (Qdrant, for example) only with a benchmark showing pgvector misses a target.

## 4. Reliability patterns

- Timeouts on every external call; retries with exponential backoff and jitter, only for
  idempotent operations.
- Circuit breakers and fallbacks in the LLM gateway (local model → alternative local model →
  graceful "unavailable"; paid providers only if approved).
- Idempotency keys on ingestion and agent tool calls.
- Background jobs are at-least-once with idempotent handlers; a dead-letter queue for poison
  messages.
- Health and readiness endpoints; graceful shutdown.

## 5. Scaling path

1. **Local:** a single API process, one worker, Postgres, Redis (Docker Compose).
2. **Cloud v1 (Azure, approved):** Container Apps for the API and worker (scale to zero when
   idle), Azure Database for PostgreSQL Flexible Server, Blob Storage, Key Vault.
3. **Scale-out triggers:** CPU or queue depth drives worker autoscaling; GPU inference is split
   into its own service only when latency or cost data demands it.
4. **Beyond:** read replicas, partitioning by tenant, a dedicated vector store, AKS. Each one
   needs an ADR with a measured justification.

## 6. Capacity reasoning template (used in every phase)

For each new component, record: the request rate, payload size, compute per request, memory,
storage growth per tenant per month, the bottleneck, and the first thing that breaks at 10× and
at 100× load.

## 7. Design exercises (Phase 15.11 practice list)

- An LLM gateway serving 1k RPS across providers with per-tenant budgets.
- RAG over 100M chunks with permission filtering.
- Real-time anomaly detection over 50k events/s.
- A feature store with point-in-time correctness.
- Meeting transcription for 10k concurrent streams.
