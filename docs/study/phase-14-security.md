# Phase 14: AI security and responsible AI

**What was built**

* `cognivex_ml.security` (from scratch):
  * **adversarial examples:** FGSM, PGD and adversarial training
  * **differential privacy:** Laplace and Gaussian mechanisms, DP mean, randomised response
  * a **membership-inference** attack
  * **label-flip poisoning** and a k-NN defence
  * **group fairness** metrics
* `apps/api`:
  * an **HMAC hash-chained audit log** with verification
  * **signed model artefacts**
  * a **prompt-injection detector**, wired into agents and RAG
  * an **output guard** (canary tokens, secret and PII redaction)
  * **per-key rate limiting**
  * **security headers**
  * a mandatory secret key in production
  * a **churn fairness audit** and a **vision robustness test**
  * **pip-audit** in CI

The method throughout: every control is tested by *attacking it*, and the measurements are
reported even when a control turns out to be weak.

---

## 1. Threat model refresher

AI systems inherit classic web threats (STRIDE) and add new ones (the OWASP LLM Top 10, MITRE
ATLAS): prompt injection, insecure output handling, training-data poisoning, model theft,
membership inference, adversarial examples and excessive agency. `docs/SECURITY.md` maps each one
to the control and phase that addresses it.

## 2. Tamper-evident audit log (`modules/audit`)

Each event stores `hash = HMAC(key, prev_hash | tenant | actor | action | resource | request_id | time)`.

* **Edit** a row and its hash no longer matches: "content altered".
* **Delete or reorder** rows and the next `prev_hash` no longer links: "link mismatch".
* **Why HMAC rather than plain SHA-256?** Someone with database access could rewrite a plain
  chain from the tampered row onwards. Without the key they can't.
* **Forks:** `UNIQUE(tenant_id, prev_hash)` means two concurrent events can't both claim the same
  predecessor. The second one fails loudly instead of silently branching the chain.
* **Timestamps** are normalised to naive UTC text before hashing. SQLite returns naive datetimes
  and Postgres aware ones, which would otherwise give different digests.
* **Tested:** editing one row is detected at that exact id, restoring it verifies again, and
  chains are per tenant.
* **Remaining gap:** truncating the *tail* (deleting the newest events) leaves a valid shorter
  chain. The fix is to anchor the head hash periodically somewhere the database admin can't
  write: a separate log service or write-once (WORM) storage.

## 3. Signed model artefacts (`core/model_store.py`)

Phase 13 stored a SHA-256 checksum next to each model. That catches corruption, but **not an
attacker who can write the volume**: they replace the file *and* update the checksum. A test does
exactly that.

Now each artefact also carries `HMAC(key, name | version | sha256(bytes))`.

* The key never sits on the model volume.
* Binding the name and version stops a validly signed file being swapped in under another name.
* Verification uses `hmac.compare_digest`, a constant-time comparison.

Production refuses to start without `COGNIVEX_SECRET_KEY` of at least 32 characters. Local and
test runs use a *publicly known* development key and log a warning. Asymmetric signing (Sigstore,
or Ed25519 keys) lets verifiers hold only a public key.

## 4. Prompt injection (`modules/security/injection.py`)

The detector has two parts:

* **Heuristic rules:** override phrases, role hijack, prompt-leak requests, forged system or role
  delimiters, exfiltration to email addresses, mass actions.
* **A classifier:** word and character n-gram TF-IDF fed to logistic regression, trained on
  synthetic attacks and benign text (domain questions plus the real knowledge-base paragraphs,
  whose ordinary imperatives like "report it within 48 hours" are what trips naive filters).

**Honest evaluation.** It trains on three attack families (override, role-play, exfiltration) and
is tested on two **held-out families** (delimiter forgery, tool abuse) using **held-out payloads**,
plus **16 novel attacks** written once before any measurement and never tuned against.

| Detector | Recall, unseen families | Recall, novel attacks | False positives |
|---|---|---|---|
| Classifier | 0.47 | 0.50 | 0 |
| Heuristics\* | 0.82 | 0.06 | 0 |
| Combined | 0.91 | **0.50** | 0 |

\* I wrote the rules knowing what the held-out families look like, so that 0.82 is inflated.
The novel set is the fair test.

**Lessons:**

* The first evaluation reported 0.98 recall, because held-out attacks shared payload phrases with
  training. Leaky evaluation flatters detectors.
* **Detection catches about half of genuinely new attacks.** It is one layer, never the defence.

**Layers in Cognivex:**

1. **Instruction/data separation:** `wrap_untrusted` and `SYSTEM_GUARD` (Phase 07).
2. **Agents:** a goal flagged as injection gets **no side-effecting tools at all**. It isn't even
   queued for approval, because an approver skimming a queue is a weak last line. Unflagged
   escalations still go to a human (Phase 11).
3. **RAG:** retrieved chunks flagged as injection are **dropped before they reach the model** and
   reported in `blocked_sources`, so an admin can clean the document. Tested with a poisoned
   warranty addendum.
4. **Least privilege:** MCP exposes only read-only tools; tools run with the caller's role.
5. **Output guard** (below), rate limits, and an audit trail.

## 5. Output guard (`output_guard.py`)

* **Canary:** a random per-process marker goes into the system prompt. If an output contains it,
  the model was talked into leaking its instructions, so the response is withheld. The canary is
  per process rather than per request so identical prompts still hit the cache.
* **Secret redaction:** Cognivex API keys, AWS access keys, private-key blocks, bearer tokens and
  `password=`-style strings.
* **PII masking** via the Phase 02 masker.
* Applied to `/v1/genai/summarise` and `/v1/genai/ask`.
* **Known gap: streaming.** A canary or secret can be split across chunks, so a streaming guard
  must buffer a sliding window. It isn't implemented, and it's noted here.

## 6. Rate limiting and headers

**Token bucket per API key:** 600 requests per minute, bursts of 120.

* Checked *after* authentication, so bad keys get 401 and spraying random keys can't drain anyone
  else's budget.
* Returns 429 with `Retry-After`.
* The key map is bounded against memory exhaustion.
* **In-memory means per process:** with N replicas the effective limit is N times higher.
  Production uses Redis (an atomic Lua script) or the API gateway's limiter.
* The test suite disables the limiter; a dedicated test checks it on its own app.

**Headers:** `nosniff`, `X-Frame-Options: DENY`, `CSP default-src 'none'`, `no-referrer`,
`Cache-Control: no-store` (tenant data must never sit in shared caches) and CORP `same-origin`.
The `/docs` pages keep their own defaults, because Swagger UI needs scripts.

## 7. Adversarial examples

**Logistic regression** (exact gradient ∂L/∂x = (p − y)w, checked against finite differences):

* FGSM with ε = 0.1 per feature cut accuracy from 0.90 to 0.58.
* For a *linear* model PGD equals FGSM, because one signed step is already optimal. The loss
  rises by ε‖w‖₁, which grows with dimension.
* Adversarial training lowered clean accuracy (0.90 → 0.86) and raised accuracy under attack at
  ε = 0.2 (0.27 → 0.39). Robustness costs accuracy.

**Vision CNN** (`POST /v1/security/robustness/vision`). ε is the maximum per-pixel change, as a
fraction of the image's contrast range:

| ε | Clean | FGSM | PGD (10 steps) |
|---|---|---|---|
| 0 | 0.987 | 0.987 | 0.987 |
| 0.01 | 0.987 | 0.880 | 0.857 |
| 0.02 | 0.987 | 0.503 | **0.260** |
| 0.05 | 0.987 | 0.080 | 0.003 |

A 2% contrast change, invisible to a person, makes the defect inspector wrong three times out of
four. For non-linear models PGD is clearly stronger than FGSM, which is why robustness claims must
be made against iterative attacks. Defences: adversarial training, input preprocessing, and
**never trusting a model alone where an attacker controls the input**.

## 8. Privacy

**Differential privacy:** M is ε-DP if adding or removing one person changes the probability of
any output by at most a factor of e^ε.

* **Laplace mechanism:** noise with scale sensitivity / ε. The test checks the noise standard
  deviation is √2 × scale.
* **DP mean:** clip each value to bound its sensitivity, then split ε between the noisy sum and
  the noisy count (sequential composition: privacy budgets add up).
* **Randomised response:** with p = 0.5, about 25% of answers are flipped, so each person has
  deniability, yet the population rate is recovered within ±0.02.

**Membership inference** (loss-threshold attack): a model's loss is lower on its own training
examples.

| Setting | Generalisation gap | Attack AUC |
|---|---|---|
| 20 features, 200 examples | 0.07 | 0.53 (little leakage) |
| 150 features, 200 examples | 0.31 | 0.66–0.70 |

**L2 regularisation did not fix it.** Raising L2 to 5 shrank the accuracy gap from 0.31 to 0.19,
but the attack AUC stayed about 0.67, because the *ranking* of losses still separates members.
Regularisation isn't a privacy guarantee. **DP-SGD** (clipped per-example gradients plus noise) is
the principled defence. It also gives a formal ε, and costs accuracy.

**Bug caught by a test:** my first Mann-Whitney AUC used plain `argsort` ranks, so identical
losses scored 0.33 instead of 0.5. Ties need average ranks (`scipy.stats.rankdata`).

## 9. Data poisoning

| Attack | k-NN defence caught | Effect |
|---|---|---|
| Random label flips (10%) | **55 / 60** | Easy: flipped points sit inside the other class |
| Targeted flips (20% of positives nearest the boundary) | **1 / 54** | Accuracy 0.998 → 0.916, undetected |

Targeted poison blends in exactly where neighbours are already mixed. Defences need *provenance*
(who supplied this label?), rate limits on feedback channels, influence analysis, and monitoring
accuracy on trusted holdout data (the Phase 13 gate).

## 10. Fairness: churn model audit (`GET /v1/security/fairness/churn`)

Churn scores decide who gets retention offers. Measured on the forward holdout, threshold 0.5:

| Region | Base rate | TPR (churners found) | FPR |
|---|---|---|---|
| East | 0.31 | **0.29** | 0 |
| North | 0.36 | 0.31 | 0 |
| South | 0.03 (1 churner) | 0.00 | 0 |
| West | 0.23 | **0.87** | 0 |

Equal-opportunity difference: 0.87. The model is also **under-confident**: mean scores sit up to
0.23 below the true churn rates.

**Lowering the threshold doesn't help the east.** At 0.3, west TPR reaches 1.0 and north 0.63, but
east stays at 0.29. The gap is in the model's *ranking* for eastern customers, not just the
cut-off.

**This finding is open.** Next steps: per-region error analysis, check whether features mean
different things by region, gather more data, consider recalibration or per-group thresholds.
Any such policy choice needs a business decision.

**Caveat:** South has a single churner, so its TPR of 0 says nothing. Always report group sizes.

**Impossibility:** with different base rates, a classifier can't be calibrated *and* have equal
FPR and FNR across groups (Kleinberg; Chouldechova). Choosing the metric is a policy decision.

## 11. Supply chain

* `pip-audit` over all 207 locked packages found **no known vulnerabilities**. It now runs as a
  separate CI job on every PR.
* `uv.lock` pins exact versions.
* Model files are pickles. They're loaded only from our own signed store, never from users.
  Prefer `safetensors` for weights from outside.

## 12. Interview questions

1. Why is an HMAC chain stronger than a hash chain? What attack still works against it?
2. An attacker can write to the model volume. Why doesn't a stored SHA-256 help?
3. Your injection detector scores 98% recall. What would you check first?
4. Why are flagged agent goals refused outright instead of sent for approval?
5. Why does FGSM equal PGD for logistic regression but not for a CNN?
6. Regularisation reduced overfitting but not membership leakage. Explain.
7. Define ε-DP. What does sequential composition mean for a dashboard of 10 DP queries?
8. Why is targeted poisoning hard to detect with neighbour checks?
9. TPR is 0.87 in one region and 0.29 in another, and lowering the threshold doesn't help. What
   next?
10. Why rate-limit after authentication rather than before?
