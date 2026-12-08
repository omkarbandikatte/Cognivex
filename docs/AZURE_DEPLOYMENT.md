# Azure Deployment Strategy

> **Nothing in this document is provisioned without explicit approval.** No Azure resources
> exist for Cognivex. Every deployment step is preceded by a written cost estimate, a budget
> alert and a teardown plan.

## 1. Target architecture (Phase 15)

```mermaid
flowchart LR
    user --> fd[Ingress: Container Apps built-in ingress / HTTPS]
    fd --> api[Container App: cognivex-api]
    api --> pg[(Azure Database for PostgreSQL Flexible Server + pgvector)]
    api --> blob[(Blob Storage)]
    api --> kv[Key Vault]
    worker[Container App: cognivex-worker / Container Apps Job] --> pg
    worker --> blob
    api --> q[Storage Queue or Service Bus]
    q --> worker
    api --> ai[Application Insights / Azure Monitor]
    worker --> ai
    acr[Azure Container Registry] --> api
    acr --> worker
    mi[Managed identities] -. RBAC .-> kv
    mi -. RBAC .-> blob
    mi -. RBAC .-> pg
```

| Component | Service | Notes |
|---|---|---|
| API, web, worker | Azure Container Apps | Scale to zero where possible; Jobs for batch/training |
| Database | PostgreSQL Flexible Server (Burstable tier) + `vector` extension | Smallest SKU; stop when idle |
| Objects | Blob Storage (LRS, Hot/Cool) | Private endpoints optional (cost) |
| Secrets | Key Vault | Accessed only via managed identity |
| Images | Azure Container Registry (Basic) or GHCR (free) | GHCR is preferred to save cost |
| Observability | Application Insights + Log Analytics | Daily ingestion cap set |
| Training compute | Container Apps Jobs (CPU) or Azure ML serverless compute, on demand | GPU only with a specific approval and cap |
| LLMs | Self-hosted small models by default; Azure OpenAI/other only if approved | |

## 2. Identity and security

- Managed identities for every app. **No connection strings with passwords** where Entra ID
  auth is supported (PostgreSQL, Blob, Key Vault).
- GitHub Actions authenticates with **OIDC federated credentials** (no long-lived secrets).
- Least-privilege RBAC role assignments, scoped to the resource group or resource.
- TLS everywhere; HTTPS-only ingress; public network access minimised.

## 3. Environments

| Env | Purpose | Lifetime |
|---|---|---|
| local | Daily development (Docker Compose) | Permanent |
| dev (Azure) | Learning deployment | **Ephemeral**: created for a session, destroyed after |
| prod-like | Capstone demo | Ephemeral, approved separately |

## 4. Cost controls (mandatory before the first resource)

1. Create a dedicated resource group and a **budget with alerts** (for example 50%, 80% and 100%).
2. Use the smallest SKUs; scale to zero; stop PostgreSQL when idle.
3. Cap Log Analytics daily ingestion.
4. Tag every resource with `project=cognivex`, `env`, `owner`, `ttl`.
5. Tear down with `az group delete` (or IaC destroy) after each session, and verify that
   nothing remains.
6. Record the actual spend in the session handover.

## 5. Deployment pipeline (planned)

`PR → CI (lint, types, tests, eval gate, image scan) → merge → build and push image → (manual
approval) → IaC deploy to dev → smoke tests → teardown`.

## 6. Open decisions (made in Phase 15)

Bicep vs Terraform; Service Bus vs Storage Queues; ACR vs GHCR; Azure ML vs Container Apps Jobs
for training; region (based on cost and data residency).
