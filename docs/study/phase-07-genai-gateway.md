# Phase 07: Generative AI engineering (the model gateway)

**What was built** (`apps/api/modules/genai`)

* A provider-neutral **gateway** with routing by task, retries with jittered backoff, **circuit
  breakers**, **fallback** chains, an exact-match **TTL/LRU cache**, context-window budgeting,
  **structured outputs** with a validation-repair loop, **streaming** (SSE) with pre-first-chunk
  fallback, a **tool-calling loop**, per-tenant **token quotas**, and a **usage ledger** that
  tracks cost and latency.
* Providers: a deterministic local `RuleBasedProvider` (free, used in tests and CI), a
  `FlakyProvider` for fault injection, and an optional `OllamaProvider` for free local open
  models (off unless `COGNIVEX_OLLAMA_URL` is set). **No paid API is called anywhere.**

---

## 1. Why a gateway?

Calling a vendor SDK directly from business code ties every feature to one vendor's API,
pricing and outages. A gateway is the single choke point where you enforce:

| Concern | Mechanism here |
|---|---|
| Vendor independence | Internal `Message` / `Completion` / `ToolCall` types; adapters translate |
| Reliability | Retry → circuit breaker → fallback provider |
| Cost | Routing (cheap model for easy tasks), caching, quotas, per-call ledger |
| Safety | System guard, untrusted-data delimiting, tool allow-list, role checks |
| Observability | Every call recorded: provider, tokens, cost, latency, cache hit |

## 2. Prompting and context engineering

* **Templates** (`prompts.py`) are versioned. Missing or extra variables raise, so a prompt
  can't silently render with `{ticket}` left in it.
* **Untrusted data** is wrapped in `<data>` tags, and the system prompt says it is data, not
  instructions. Closing tags inside the payload are neutralised (tested). This is mitigation,
  not prevention; see Phase 14.
* **Context budget** (`tokens.py`): the system prompt is always kept, then the newest turns until
  the budget is used. The function returns how many turns were dropped, so a caller can
  summarise them instead of losing them silently. Token counts are estimates (~4 characters per
  token) for budgeting only. Billing uses provider-reported usage.

## 3. Structured outputs

Ask for JSON that matches a JSON Schema (generated from a Pydantic model), then **parse and
validate**. If validation fails, send the error back and ask for corrected JSON, up to
`max_repairs` times. The test makes the provider return truncated JSON first: the gateway
repairs it in one extra call. In production, prefer providers' native constrained decoding
(JSON mode / grammar-constrained sampling), and keep validation anyway: schema-valid doesn't
mean semantically right.

## 4. Tool calling

```
user question ─► model (with tool specs) ─► tool_call{name, args}
          ▲                                       │ validate args against schema
          │                                       │ check caller role
          └──── tool result message ◄── execute with caller's tenant_id
```

Rules that keep it safe:

1. The model **chooses** among vetted functions and never gets raw database or code access.
2. Arguments are **validated** against types and ranges; unknown keys are rejected. The test
   tries to sneak in `tenant_id` and it is refused.
3. Tenant and identity come from the **authenticated principal**, never from model output.
4. A **step limit** stops infinite loops.

## 5. Reliability primitives

* **Backoff with full jitter:** sleep ~ U(0, min(cap, base·2^attempt)). Without jitter,
  synchronised clients retry together and re-overload the service.
* **Retry only transient faults** (timeouts, 429, 5xx). A 400 or 401 will never succeed, so
  retrying it just wastes money (tested: called exactly once).
* **Circuit breaker:** closed → (N failures) → open (fail fast) → (cooldown) → half-open (one
  trial) → closed or open.
* **Streaming fallback:** you can fall back only before the first chunk. After bytes reach the
  client, the error has to be surfaced (`event: error`).

## 6. Caching and cost

* Exact-match cache key = SHA-256 of (task, messages, tools, schema, max_tokens). This is only
  valid for deterministic calls (temperature 0). A cached reply costs $0 and is recorded with
  `cached=true`.
* **Semantic caching** (embedding similarity) gets more hits but risks returning an answer to a
  *different* question. It needs a threshold and evaluation.
* Cost = in_tokens/1000 × price_in + out_tokens/1000 × price_out. The prices here are
  hypothetical, to demonstrate accounting. Every provider used actually costs $0.
* **Quotas:** a rolling 24-hour token budget per tenant returns **429** when exceeded. This
  guards against runaway loops and abusive tenants.

## 7. Endpoints

| Endpoint | Role | What it shows |
|---|---|---|
| `POST /v1/genai/summarise` | analyst | Routing, caching, cost, fallback attempts |
| `POST /v1/genai/summarise/stream` | analyst | SSE streaming |
| `POST /v1/genai/extract-ticket` | analyst | Structured output (`TicketExtraction`) with repair |
| `POST /v1/genai/ask` | analyst | Tool loop over revenue trend / forecast / anomalies |
| `GET /v1/genai/usage` | admin | Tokens, cost, cache hits, latency by provider and task |

**Privacy:** the ledger stores counts, not prompts or outputs, because those may contain
customer data.

## 8. Evaluation (honest limits)

The rule-based provider makes every mechanism testable and deterministic, but it is **not** a
language model. Its "answers" are templates. To evaluate a real model, run the same endpoints
with Ollama and score a golden set: field-level accuracy for extraction, tool-selection
accuracy for `/ask`, and faithfulness of summaries. Phase 08 adds retrieval evaluation, and
Phase 13 adds evaluation pipelines and tracing.

## 9. Interview questions

1. Design a fallback chain for a chat feature. What can and can't be retried mid-stream?
2. Why add jitter to backoff? Sketch the thundering-herd failure.
3. Which errors should never be retried? Why does that matter for cost?
4. When is response caching unsafe? Compare exact vs semantic caching.
5. A tool-calling model returns `{"tenant_id": 7}` as an argument. What should happen, and why?
6. How do you guarantee valid JSON from a model? What does validation still not guarantee?
7. How would you cap a single tenant's spend without affecting others?
8. Why does the ledger avoid storing prompts? What would you store for debugging instead?
