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

## 6. Decisions (Phase 15)

| Decision | Choice | Why |
|---|---|---|
| IaC | **Bicep** | Native to Azure, no state file to secure or lock (ARM is the state), `what-if` previews. Terraform wins for multi-cloud. |
| Images | **GHCR** | Free; ACR Basic is about $5/month. ACR is better for private networking and geo-replication. |
| Model artefacts | **Azure Files share** mounted at `/app/models` | The model store is file-based; no code change. Trade-off: SMB mounts need the storage account key. |
| Database auth | **Entra ID tokens only** (`passwordAuth: Disabled`) | No database password exists anywhere. The managed identity's token is fetched for each new connection; the pool recycles at 30 min. |
| Identity | **User-assigned** managed identity | It exists before the app, so Key Vault references and the DB admin entry work on the first revision. |
| Network | Public endpoints, TLS, Entra-only auth | Private endpoints and a VNet cost roughly $7+/month each, plus NAT. They're documented as the hardening step. |
| Queue / worker | **Not deployed** | Nothing in Cognivex needs async work yet. Training runs inside the API (small models). Add Container Apps Jobs plus a Storage Queue when it does. |
| Training compute | Container Apps Jobs (CPU) when needed | Azure ML is too heavy for these model sizes. |
| Region | `eastus` default (parameter) | Cheapest common region. Change it for data residency. |

## 7. What is in `infra/azure/`

```
main.bicep                 orchestrates the modules; parameters: image, ttl, alertEmail, secretKey
modules/monitoring.bicep   Log Analytics (30 d retention, 0.1 GB/day cap) + App Insights (Entra-only ingestion)
modules/identity.bicep     user-assigned managed identity for the API
modules/keyvault.bicep     RBAC vault, soft delete; the identity gets "Key Vault Secrets User" only
modules/storage.bicep      StorageV2 LRS, TLS 1.2, no public blobs; "models" file share (5 GiB)
modules/postgres.bicep     Flexible Server B1ms, PG 16, 32 GB, no HA, no geo-backup, Entra-only auth
modules/containerapp.bicep environment + API app: scale 0-3, HTTPS only, probes, Key Vault secret reference
modules/budget.bicep       monthly budget: alerts at 50/80/100% actual, 100% forecast
```

`infra/tests/test_azure_policy.py` compiles the templates **locally** (no Azure calls) and asserts:

* tags on every resource
* no expensive services
* the budget thresholds and the log cap
* scale to zero
* Entra-only PostgreSQL
* a Key Vault reference (never a literal secret)
* exactly one role assignment, read-only
* TLS and HTTPS-only transport
* all three probes
* no default values for the secret, image, email or ttl parameters

To check the tests bite, I enabled PostgreSQL password auth: the suite failed. It runs in CI with
the other tests.

## 8. Cost estimate (December 2026 East US list prices, from the Azure Retail Prices API)

| Resource | Unit price | Always on (month) | One 4-hour session |
|---|---|---|---|
| PostgreSQL B1ms compute | $0.017/hour | $12.41 | $0.07 |
| PostgreSQL storage 32 GB | $0.115/GB-month | $3.68 | ~$0.02 (billed while it exists) |
| Container Apps 0.5 vCPU / 1 GiB, active | $0.000024/vCPU-s, $0.000003/GiB-s | $0 when scaled to zero; ~$41 if never idle | ~$0.22 if busy the whole time |
| Log Analytics ingestion | $2.30/GB, capped at 0.1 GB/day | ≤ $6.90 worst case | pennies |
| Files 5 GiB, Key Vault operations | $0.06/GB-month, $0.03 per 10k ops | ~$0.35 | ~$0 |
| **Total** | | **~$17/month idle, DB on** | **< $0.50** |

Notes:

* Container Apps has a monthly free grant per subscription for consumption vCPU-seconds, GiB-seconds
  and requests, so light use is usually free. Check the current grant on the pricing page.
* Stopping PostgreSQL stops compute billing, but not storage. Azure restarts a stopped server
  automatically after 7 days.
* Prices change. Re-run the query in the Phase 15 notes before deploying, or use the pricing
  calculator.

## 9. Runbook (only after explicit cost approval)

1. **One-time Azure setup, done by a person:**
   1. Create an Entra app registration with a federated credential for
      `repo:<owner>/Cognivex:environment:azure-dev`.
   2. Grant it Contributor and User Access Administrator, **scoped to the resource group** (the
      template creates one role assignment).
2. **One-time GitHub setup:**
   1. Create the environment `azure-dev` with a required reviewer.
   2. Add vars `AZURE_CLIENT_ID`, `AZURE_TENANT_ID` and `AZURE_SUBSCRIPTION_ID`.
   3. Add secrets `COGNIVEX_SECRET_KEY` (48 random characters) and `BUDGET_ALERT_EMAIL`.
   4. Make the GHCR package public, or add registry credentials to the app.
3. **Deploy:** run *Azure deploy (manual, billable)*, type the acknowledgement and approve the
   environment. It then:
   1. runs the policy tests
   2. builds and pushes the image tagged with the commit SHA
   3. runs `what-if`
   4. deploys
   5. smoke-tests `/health`, retrying through the cold start
4. **First start:** the container runs `alembic upgrade head`, then serves.
   * Seeding demo tenants is a deliberate manual step (`cognivex seed` via
     `az containerapp exec`), so production never ships demo keys by accident.
5. **Teardown:** run *Azure teardown*. It refuses groups not tagged `project=cognivex`, deletes the
   group and verifies nothing tagged remains. Record the actual spend in `SESSION_HANDOVER.md`.

**Status: nothing is deployed.** The templates compile and pass policy tests. No Azure resource,
role or budget has been created, and no cost has been incurred.
