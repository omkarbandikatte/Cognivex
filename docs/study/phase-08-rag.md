# Phase 08: Retrieval-augmented generation (RAG)

**What was built**

* `cognivex_ml.retrieval`: fixed, recursive and markdown-section **chunking**, **BM25** with an
  inverted index, **flat** and **IVF** vector indexes, **reciprocal rank fusion**, **MMR**, and
  retrieval metrics (**recall@k, MRR, nDCG**).
* `apps/api/modules/rag`: a per-tenant knowledge base with **permission-aware hybrid
  retrieval**, grounded answers with **numbered citations** and citation validation,
  **abstention**, and an evaluation endpoint over a golden question set.

---

## 1. Why RAG?

LLMs don't know your private, changing data, and they make up plausible facts. RAG retrieves
relevant passages at question time and asks the model to answer *from them*, with citations.
Compared with fine-tuning:

| | RAG | Fine-tuning |
|---|---|---|
| Fresh / changing facts | Re-index in seconds | Retrain |
| Citations, auditability | Natural | Hard |
| Access control | Filter per user | Baked into weights (can't un-know) |
| Teaching style or format | Weak | Strong |

**Rule of thumb:** RAG for knowledge, fine-tuning for behaviour.

## 2. The pipeline

```
ingest: parse → sections (heading path) → chunks → embed + BM25 index   (per tenant)
query:  role pre-filter → BM25 top-N ┐
                        → dense top-N ┴─ RRF → top-k → [abstain?] → grounded prompt → answer + citations
```

## 3. Chunking

**File:** `retrieval/chunking.py`

* **Markdown sections first:** the heading path ("Returns > Damaged goods") is a strong
  retrieval signal, so it is prepended to every chunk.
* **Recursive splitting:** split on paragraph, then line, then sentence, then word, and pack
  greedily up to `max_chars`. Chunks end on sentence boundaries (tested).
* **Size trade-off:** large chunks give blurry embeddings and waste tokens; small chunks lose
  context. Overlap protects facts that straddle a boundary.

## 4. Lexical retrieval: BM25

**File:** `retrieval/bm25.py`

\[ \text{score}=\sum_{t\in q}\text{IDF}(t)\,\frac{tf\,(k_1+1)}{tf+k_1(1-b+b\,|d|/\text{avgdl})} \]

k₁ saturates term frequency and b normalises for length. The test checks one score against a
hand calculation. BM25 is excellent for IDs, SKUs and exact terms, and blind to paraphrase.

## 5. Dense retrieval and vector indexes

**Files:** `retrieval/vector.py`, `modules/rag/index.py`

* **Embedder:** LSA (TF-IDF word + char n-grams → truncated SVD). It is CPU-only and needs no
  model download. A production deployment swaps in a sentence-embedding model (e5, bge) behind
  the same `embed()` and stores vectors in **pgvector**.
* **Flat index:** exact cosine search, O(N·d) per query.
* **IVF:** k-means cells; probe the nearest `n_probe` cells. The test shows recall rising with
  probes, exact at `n_probe = n_lists`. **HNSW** (a graph) is pgvector's and Qdrant's default
  because it gives better recall per millisecond, at the cost of memory.

## 6. Hybrid retrieval and diversification

* **RRF:** \(\sum_r 1/(60+\text{rank}_r)\). It uses ranks only, so BM25 and cosine scores never
  need calibrating against each other.
* **MMR:** trades relevance for novelty, so near-duplicate chunks don't fill the context
  (tested: at λ=1 the near-duplicate is picked; at λ=0.3 the diverse chunk is).
* **Rerankers:** a cross-encoder scores (query, chunk) jointly. It is far more accurate than
  bi-encoder similarity, but too slow for the whole corpus, so it is applied to the top 20–50
  only.

## 7. Permission-aware retrieval

The role filter is applied **before ranking** (`allowed` mask → `-inf` similarity, BM25 postings
skipped). **Post-filtering** (take the top k, then drop forbidden chunks) is wrong for two
reasons:

1. It returns fewer than k results.
2. Forbidden content has already flowed through scoring, caches and logs.

Tenant isolation is structural: one index per tenant, built only from that tenant's rows. The
tests prove a viewer never sees "Internal pricing guidelines", and that Helio and Orbit each get
their own return window (30 vs 14 days).

## 8. Grounding, citations and abstention

* Sources are numbered and wrapped as untrusted data. The system prompt says "answer only from
  sources, cite [n], say you don't know otherwise".
* **Citation validation:** any `[n]` outside 1…len(sources) is reported in
  `invalid_citations`, which catches fabricated references.
* **Abstention — a real failure found while building this:**
  * LSA cosine similarity was useless as an out-of-domain signal. The gibberish query
    "zzqx vprt wlkj" scored **0.98** against a chunk, because LSA vectors are anisotropic.
  * The fix is **coverage**: the share of the query's TF-IDF norm that survives projection into
    the corpus subspace. In-domain questions scored 0.171–0.472, and out-of-domain ones
    0.041–0.166.
  * Rule: abstain when there's no lexical match and coverage < 0.15.
  * The margin is thin: "what is the capital of France" (0.166) still gets an answer. A
    production system calibrates the threshold on labelled in/out-of-domain queries, or asks
    the model to judge whether the sources are sufficient.

## 9. Evaluation

**Actual results** (Helio, 15 chunks, 13 golden questions with paraphrases, document-level):

| Mode | Recall@3 | Recall@1 | MRR |
|---|---|---|---|
| BM25 | 0.846 | 0.846 | 0.846 |
| Dense (LSA) | **1.000** | 0.923 | 0.962 |
| Hybrid (RRF) | **1.000** | 0.923 | 0.962 |

BM25 misses paraphrases entirely ("guarantee" vs "warranty", "smashed" vs "damaged"). The one
top-1 miss for hybrid is "The gearbox arrived smashed": Warranty ranks first on the exact word
"gearbox", and Returns › Damaged goods comes second. A cross-encoder reranker is the usual fix.

**Caveat:** 13 questions on a 15-chunk corpus is a smoke test, not a benchmark. Generation
quality (faithfulness, answer relevance) needs a real model and LLM-as-judge or human review.
The local rule-based provider only echoes the top sources.

## 10. Advanced patterns (concepts)

* **Query rewriting / multi-query / HyDE:** generate alternative queries or a hypothetical
  answer, retrieve for each, then fuse.
* **Parent-child chunks:** retrieve small chunks for precision, then send their parent section
  for context.
* **Graph RAG:** extract entities and relations into a graph and retrieve by traversal. This
  suits "how is X connected to Y" questions.
* **Agentic RAG:** the model decides when and what to retrieve, and iterates (Phase 11).

## 11. Interview questions

1. Why is post-filtering by permission a security bug, not just a recall bug?
2. Explain RRF. Why not just add the BM25 and cosine scores?
3. Your RAG answers confidently from the wrong document. Where do you look first: retrieval or
   generation? Which metric tells you?
4. When does BM25 beat dense retrieval? Give two concrete query types.
5. IVF with n_lists=1000 and n_probe=10: roughly what fraction of vectors is scanned? What's
   the risk?
6. Why can a cosine-similarity threshold fail to detect out-of-domain questions?
7. How would you evaluate faithfulness at scale?
8. Chunk size 2,000 vs 200 tokens: walk through the trade-offs.
