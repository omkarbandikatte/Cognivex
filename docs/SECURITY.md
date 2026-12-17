# Security

Security is threaded through every phase (T-SEC) and deepened in Phase 14.

## 1. Assets

Tenant data (tables, documents, audio, images); credentials and API keys; model weights and
prompts; audit logs; the platform's ability to take actions (agent tools); cloud spend.

## 2. Threat model (initial; STRIDE + OWASP LLM Top 10 + MITRE ATLAS)

| Threat | Example in Cognivex | Primary controls | Phase |
|---|---|---|---|
| Spoofing | Stolen API key/JWT | OIDC/OAuth2, short-lived tokens, key hashing, rotation | 14 |
| Tampering | Altered audit log or training data | Hash-chained audit log, DVC hashes, signed artefacts | 02, 14 |
| Repudiation | "I didn't approve that agent action" | Approval records in the audit log | 11, 14 |
| Information disclosure | Cross-tenant retrieval; PII in prompts/logs | Tenant context + Postgres RLS, ACL pre-filtering, PII redaction, log scrubbing | 01, 08, 14 |
| Denial of service | Huge uploads; token-burning prompts | Size limits, rate limits, per-tenant budgets, timeouts | 02, 07 |
| Elevation of privilege | Agent tool used beyond the user's rights | Tools run with the *caller's* permissions; approval gates | 11 |
| Prompt injection (direct/indirect) | Malicious document instructs the model to exfiltrate data | Instruction/data separation, output filtering, least-privilege tools, no secrets in context | 07, 08, 11, 14 |
| Insecure output handling | LLM output rendered as HTML/SQL/shell | Treat output as untrusted: escape, validate and never execute directly | 07 |
| Training data poisoning | Poisoned uploaded data skews models | Validation, provenance, anomaly checks on training data | 02, 14 |
| Supply chain | Malicious pickle/model weights; dependency hijack | `safetensors` only, hash-pinned dependencies, trusted sources, scanning | 01, 06, 14 |
| Model theft / extraction | Querying to clone a model | Rate limits, monitoring | 14 |
| Adversarial examples | Perturbed images fool the classifier | Robustness evaluation, input validation | 14 |
| Excessive agency | Agent performs irreversible actions | Approval gates, allow-lists, dry-runs, step budgets | 11 |

## 3. Baseline controls (from Phase 01)

- Secrets only in environment variables or a secret manager; `.env` git-ignored;
  `.env.example` contains placeholders only.
- Parameterised SQL only (SQLAlchemy). No string-built queries.
- Pydantic validation at every trust boundary (HTTP, files, LLM output, tool arguments).
- Dependency pinning via `uv.lock`; `pip-audit`, or an equivalent, in CI (from 1.14).
- Containers run as non-root with minimal base images.
- Never load untrusted pickle/joblib; models are loaded only from our own registry. Prefer
  `safetensors`.
- Logs contain no secrets or raw PII.

## 3a. Implemented controls (status after Phase 14)

| Threat | Implemented control | Verified by | Known gap |
|---|---|---|---|
| Audit tampering | HMAC hash chain per tenant, fork-proof unique link, `GET /v1/security/audit/verify` | Edited row detected at its id | Tail truncation: anchor the head hash externally |
| Model artefact tampering | HMAC signature binding name, version and content; prod requires `COGNIVEX_SECRET_KEY` | Swapped file with a fixed checksum is rejected | Symmetric key; asymmetric signing (Sigstore) for third-party verifiers |
| Direct/indirect prompt injection | Detector (rules + classifier); flagged agent goals get no side-effecting tools; flagged RAG chunks dropped | Held-out families and novel attacks | Detector catches about 50% of novel attacks: one layer only |
| Instruction leakage / secret output | Canary token, secret and PII redaction on GenAI outputs | Unit tests | Streaming responses not guarded |
| Abuse / cost runaway / extraction | Token bucket per key (429 + `Retry-After`) | Dedicated app test | In-memory, so per process; use Redis or the gateway with replicas |
| Browser-side attacks on API responses | `nosniff`, `DENY` framing, strict CSP, `no-store` | Header test | n/a |
| Adversarial inputs (vision) | Robustness report under FGSM/PGD | PGD at ε = 0.02 cuts accuracy 0.99 → 0.26 | No defence deployed yet |
| Unfair outcomes (churn) | Fairness audit endpoint | Region TPR 0.29–0.87 | Open finding, see Phase 14 notes |
| Vulnerable dependencies | `pip-audit` CI job over `uv.lock` | 0 known vulnerabilities (207 packages) | n/a |

## 4. Per-module security checklist (T-SEC, used in every PR)

- [ ] Inputs validated (type, size, format) at trust boundaries
- [ ] AuthN/AuthZ enforced; tenant scoping verified by a test
- [ ] No secrets in code, logs, prompts or test fixtures
- [ ] Untrusted content (documents, tool outputs, LLM outputs) never executed or trusted as instructions
- [ ] Resource limits (timeouts, sizes, rate, tokens, cost)
- [ ] Dependencies reviewed (licence, maintenance, known vulnerabilities)
- [ ] Failure modes are safe (fail closed for authz)
- [ ] Audit events emitted for security-relevant actions

## 5. Responsible AI

Fairness evaluation where models affect people; transparency via model cards and data sheets;
human oversight for consequential actions; documented limitations and intended use.

## 6. Repository hygiene (public repo)

This repository is **public**. Never commit credentials, private datasets, personal data or
detailed personal assessment records. Detailed learning records live in `private/` (git-ignored).
If a secret is ever committed: rotate it immediately (history rewriting alone is insufficient),
then remove it.

## 7. Reporting

This is a personal learning project. Security issues can be reported privately to the
repository owner through GitHub.
