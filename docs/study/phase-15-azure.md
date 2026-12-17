# Phase 15: AI system design and Azure

**What was built:**

* infrastructure-as-code for the whole Cognivex stack in **Bicep** (`infra/azure/`)
* **policy-as-code tests** that compile the templates and enforce security and cost rules
* **passwordless PostgreSQL** (Entra ID tokens from a managed identity)
* **manual, cost-gated** deploy and teardown pipelines with GitHub OIDC
* a cost estimate from real list prices

**Nothing is deployed.** Deploying costs money and needs your explicit approval. Everything here
was verified locally: the templates compile, lint and pass the policy tests, and the container
image builds.

---

## 1. Target architecture

```mermaid
flowchart LR
    client -->|HTTPS| ing[Container Apps ingress]
    ing --> api[cognivex-api<br/>0-3 replicas]
    api -->|Entra token, TLS| pg[(PostgreSQL Flexible<br/>B1ms, Entra-only)]
    api -->|SMB mount| files[(Azure Files: models)]
    api -. secret ref .-> kv[Key Vault]
    api --> logs[Log Analytics +<br/>App Insights]
    id[User-assigned<br/>managed identity] -. Secrets User .-> kv
    id -. DB admin .-> pg
    gh[GitHub Actions<br/>OIDC] -->|push image| ghcr[GHCR]
    ghcr --> api
```

**Why a modular monolith in a single container app?**

* All the modules share a database and a request path. Splitting them into services would add
  network hops, distributed transactions and deployment coupling, and nothing in the current
  load needs that.
* Signals that would justify a split:
  * training jobs starving API latency (move training to Container Apps Jobs)
  * a module needing a GPU
  * independent scaling needs
  * team ownership boundaries

## 2. Infrastructure as code: Bicep vs Terraform vs clicking

* **Clicking in the portal** isn't reviewable or repeatable, and it drifts.
* **IaC** turns the environment into a reviewed diff: the same PR process as code.
* **Bicep** compiles to ARM JSON.
  * Azure itself is the state, so there's no state file to secure, lock or lose.
  * `what-if` previews changes.
  * Weakness: Azure only.
* **Terraform** is multi-cloud with a huge provider ecosystem.
  * It needs a remote state backend, with locking.
  * The state contains secrets in plain text.

Key Bicep ideas used here:

* **Modules:** one per concern, each compiled to a nested deployment.
* **`uniqueString(resourceGroup().id)`:** deterministic name suffixes. Storage and Key Vault names
  are globally unique.
* **`@secure()` parameters:** never logged or shown in deployment history.
* **`existing` resources:** reference a resource without managing it.
* **`listKeys()`:** read a key at deploy time without putting it in source.

## 3. Identity: the most important part

**Managed identity.** Azure gives the app an identity in Entra ID. Code gets tokens from the local
identity endpoint, so **no credential exists in config, code or environment**.

* **User-assigned vs system-assigned:** a user-assigned identity exists *before* the app.
  * Its role assignment and its database admin entry are ready when the first revision starts.
  * With a system-assigned identity, the first revision fails to read its Key Vault secret,
    because the grant doesn't exist yet. That's a classic chicken-and-egg problem.

**Passwordless PostgreSQL** (`core/db.py`):

```python
@event.listens_for(engine, "do_connect")
def _token(dialect, conn_rec, cargs, cparams):
    cparams["password"] = token_provider()  # Entra access token as the password
```

* **Why `do_connect`?** It fires for every *new* physical connection, so each one presents a fresh
  token. The Azure SDK caches tokens until near expiry, so this is cheap.
* **Why `pool_recycle=1800`?** Tokens live about 60–90 minutes. Pooled connections stay valid after
  the token that opened them expires, and recycling them every 30 minutes keeps the whole pool
  aligned with token lifetimes.
* **`passwordAuth: 'Disabled'`:** no password exists anywhere, so none can leak.
* Tests check that every new connection calls the provider and that the token never appears in the
  URL.

**Key Vault references.** The container app's secret holds a *Key Vault URL* plus the identity, not
the secret value. The platform resolves it at start-up.

* The HMAC key that signs models and the audit chain (Phase 14) lives only in Key Vault.
* The identity has **Key Vault Secrets User** (read secrets) on that vault only: least privilege.

**GitHub to Azure via OIDC.**

* GitHub mints a short-lived OIDC token for a specific repo and environment.
* Azure trusts that exact subject (`repo:<owner>/Cognivex:environment:azure-dev`) through a
  federated credential.
* There's no client secret to rotate or leak. A stolen workflow log contains nothing reusable.

## 4. Reliability

**Three probes:**

* **Startup** (generous: 30 × 5 s): covers migrations and imports.
* **Liveness:** restarts a hung process.
* **Readiness:** removes a replica from load balancing while it can't serve.

Mixing them up causes restart loops. For example, a liveness probe that checks the database
restarts healthy apps during a database blip.

**Other reliability decisions:**

* **Scale 0 → 3 on concurrent requests (30 per replica).**
  * Scale to zero costs nothing when idle. The price is a **cold start** of several seconds while
    the container boots and imports PyTorch. The smoke test retries for that reason.
  * For a latency SLO, set `minReplicas: 1` and accept about $10–40/month.
* **Migrations on start-up** are fine with one replica. With several replicas starting at once,
  they would race. Production runs migrations as a separate Job before the rollout.
  * Alembic plus Postgres transactional DDL makes a failed migration roll back.
  * An expand/contract (two-phase) migration pattern keeps old and new code compatible during a
    rollout.
* **Single active revision:** new revisions take over after their readiness probe passes. Multiple
  revisions with traffic splitting give canaries, which complements the model canary from
  Phase 13.
* **State:**
  * The API is stateless apart from two things.
  * **Model files** on a shared Azure Files mount are visible to every replica.
  * **The in-memory rate limiter and model cache** are per replica. They need Redis or the
    gateway's limiter once there's more than one replica (Phase 14 notes).

## 5. Cost engineering

Real December 2026 East US list prices, from the public Azure Retail Prices API:

| Item | Price | Insight |
|---|---|---|
| PostgreSQL B1ms | $0.017/hour (about $12.41/month) | The biggest fixed cost. Stop it when idle; storage still bills. |
| Container Apps | $0.000024/vCPU-s active | Scale to zero, so idle costs $0. A free monthly grant covers light use. |
| Log Analytics | **$2.30/GB** | The sneaky one. |

**A real mistake I caught:** I first capped logs at 0.5 GB/day, which allows about $34/month of
ingestion against a $30 budget. The cap is now 0.1 GB/day (at most about $7/month), and a policy
test enforces it.

**Budgets alert; they don't stop anything.** Alerts fire at 50%, 80% and 100% of actual spend, and
at 100% of *forecast* spend, which warns before the money is gone. The real control is
**ephemeral environments:**

* deploy for a session
* `az group delete` afterwards
* the `ttl` tag records the intended deletion date

An always-on environment costs about $17/month with the database running. A 4-hour session costs
under $0.50.

**Deliberately excluded, and the policy test fails if they appear:**

* ACR (GHCR is free)
* private endpoints and application gateways (about $7–$250/month)
* an Azure ML workspace
* HA and geo-redundant backups for the database

Each of these is a real production upgrade, chosen per risk.

## 6. Security posture and known gaps

| Control | Gap and upgrade path |
|---|---|
| Entra-only DB auth | The database accepts connections from any Azure service (firewall `0.0.0.0`). Upgrade: VNet integration plus private endpoint. |
| App identity is the DB **admin** | Production: create a narrow DB role for the app and keep admin for the migration job. |
| Azure Files needs the storage account key | Upgrade: a Blob-backed model store with managed identity, then `allowSharedKeyAccess: false`. |
| Public ingress | Front Door plus WAF for internet exposure, or internal ingress with a VNet. |
| Image pulled by tag `:<sha>` | Pin by digest and sign images (cosign) for supply-chain integrity. |

## 7. Policy as code

`infra/tests/test_azure_policy.py` compiles `main.bicep` and walks every resource, including the
nested module deployments. Example assertions:

```python
assert pg["passwordAuth"] == "Disabled"
assert "keyVaultUrl" in secrets["secret-key"] and "value" not in secrets["secret-key"]
assert len(roles) == 1  # exactly one, read-only, role grant
assert cap <= 0.1  # log ingestion can't blow the budget
assert not FORBIDDEN_TYPES & set(resources)  # no surprise expensive services
```

To prove the tests bite, I enabled PostgreSQL password auth and the suite failed. The same idea at
organisation scale is **Azure Policy**, which denies non-compliant resources at deploy time
whoever deploys them.

## 8. Deployment pipeline

`azure-deploy.yml` is **`workflow_dispatch` only** and has four gates:

1. A person starts it.
2. They type "I approve Azure costs".
3. The `azure-dev` environment requires a reviewer.
4. Federation only exists once someone sets it up in Azure.

Steps:

1. policy tests
2. build and push the image, tagged with the commit SHA (never `:latest`, so rollbacks name an exact
   build)
3. `what-if`
4. deploy
5. smoke test

`azure-teardown.yml` refuses any group not tagged `project=cognivex`, then deletes it and verifies
nothing is left.

## 9. Scaling Cognivex further (design discussion)

| Pressure | Change |
|---|---|
| Training blocks API latency | Move training to Container Apps **Jobs** triggered through a Storage Queue; the API returns 202 with a job id. |
| Many replicas | Redis for rate limits, the LLM response cache and the model-cache invalidation signal. |
| Vector search at millions of chunks | pgvector HNSW index (already Postgres), then a dedicated store (Qdrant or Azure AI Search) if recall or latency demands it. |
| LLM cost | The Phase 07 gateway's budget plus cache. Route to small models first. Azure OpenAI only with an approved spend cap. |
| Multi-region | Read replicas, Front Door, and the hard part: tenant data residency. |

## 10. Interview questions

1. Why a user-assigned identity instead of system-assigned for this app?
2. Walk through how the app authenticates to PostgreSQL. What happens when a token expires on a
   pooled connection?
3. A budget alert fired at 100%. Why are resources still running, and what should have prevented
   it?
4. Liveness vs readiness: what goes wrong if liveness checks the database?
5. Why are migrations-on-start-up unsafe with 3 replicas, and what's the fix?
6. What can an attacker who steals a GitHub Actions log for this repo do in Azure?
7. Bicep has no state file. What does Terraform's state give you, and what does it cost?
8. Name three things scaling the API to 3 replicas breaks in Cognivex today.
9. Why is log ingestion the cost line that surprises teams?
10. The database firewall allows `0.0.0.0`. Why is that acceptable here, and when isn't it?
