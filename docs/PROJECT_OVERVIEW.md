# Project Overview

## 1. Vision

Cognivex is an **enterprise AI intelligence platform**. An organisation (a *tenant*) connects
its data: tables, events, documents, images, recordings. Cognivex returns analysis that people
can act on and audit. Every answer is traceable to its evidence, every model is measured, and
every action an AI takes is governed.

Cognivex is also a **curriculum**. Each platform capability exists because it teaches a core
AI Engineering competence in a realistic setting. Its quality is judged by whether the engineer
who built it can defend every design decision.

## 2. Fictional reference tenant

So we never need private or real company data, the platform is developed against a fictional
tenant: **Helio Components Ltd.**, a mid-sized B2B manufacturer. Its data is synthetic or comes
from openly licensed public datasets:

| Data | Source (planned) | Used for |
|---|---|---|
| Orders, customers, products, invoices | Synthetic generator (Phase 02) | SQL analytics, forecasting, churn, recommendations |
| Sensor/transaction events | Synthetic stream generator | Streaming, anomaly detection |
| Support tickets and customer feedback | Synthetic + public text datasets | Classification, sentiment, NER, topics |
| Policies, manuals, contracts (PDF/HTML) | Generated and public-domain docs | RAG, citations, permissions |
| Scanned invoices/forms, product photos | Public datasets (e.g. receipts, small image sets) | OCR, detection, CLIP |
| Meeting recordings | Self-recorded or public speech datasets | ASR, diarisation, summaries |

A second fictional tenant (**Orbit Logistics**) is added in Phase 08/14 to prove tenant isolation.

## 3. Users and roles

| Role | Needs |
|---|---|
| Analyst | Ask questions of data and documents, see forecasts and anomalies, export reports |
| Operations manager | Alerts, ticket routing, approve agent actions |
| Knowledge worker | Search documents, get cited answers, meeting summaries |
| Tenant admin | Manage users, roles, data sources, model settings, budgets |
| Platform engineer (you) | Train, evaluate, deploy, monitor and secure models and services |

## 4. Capability map (feature ↔ learning)

| # | Cognivex feature | Core learning |
|---|---|---|
| F1 | Platform core: tenants, users, RBAC, API, audit log | Python, typing, testing, SQL, FastAPI, security basics |
| F2 | Ingestion and data quality service | Data engineering, validation, ETL, streaming |
| F3 | Business insights: forecasting, churn, segments, anomalies, recommendations | Classical ML, statistics, evaluation |
| F4 | Neural models: tabular MLP, document-image CNN, sequence models, autoencoder anomalies | Deep learning |
| F5 | Text analytics: ticket routing, sentiment, entity extraction, topics | NLP |
| F6 | "Helio-GPT" mini language model and fine-tuned small LLM | Transformers and LLMs |
| F7 | LLM gateway: providers, routing, fallbacks, structured output, caching, cost | Generative AI engineering |
| F8 | Knowledge base and cited Q&A | RAG |
| F9 | Document and image intelligence | Computer vision and multimodal |
| F10 | Meeting intelligence | Audio and speech |
| F11 | Agents and workflow automation with approvals; MCP server | Agentic AI |
| F12 | Adaptive routing (bandits) and RL lab | Reinforcement learning |
| F13 | Model registry, serving, monitoring, retraining | MLOps/LLMOps |
| F14 | Guardrails, red-team suite, privacy and fairness reports | AI security and responsible AI |
| F15 | Cloud deployment on Azure | System design and cloud |

## 5. Scope

**In scope:** a working local platform with all features above; reproducible training and
evaluation; tests and benchmarks; an optional, approved, cost-capped Azure deployment.

**Out of scope (for now):** real customer data; large-scale pretraining; paid managed AI services
unless approved; mobile apps; a high-availability production SLA.

## 6. Success criteria

1. Every curriculum module reaches **Mastered** under the gate in
   [MODULE_ACCEPTANCE_CRITERIA.md](MODULE_ACCEPTANCE_CRITERIA.md).
2. Each feature has automated tests, a recorded evaluation against a baseline, and documented
   limitations.
3. The platform runs locally with one command (`docker compose up` / `make dev`) on an
   Apple Silicon laptop.
4. You can pass the final comprehensive exam and architecture defence without assistance.

## 7. Constraints

- Hardware: Apple M2, 16 GB unified memory. Disk is limited (about 25 GB free at setup), so we use
  small models, quantised weights, shared caches and a disk budget (see [TECH_STACK.md](TECH_STACK.md)).
- Cost: free and open-source first. Every paid API call or cloud resource needs explicit approval.
- Public repository: no secrets, no private data, no personal assessment detail in Git.
