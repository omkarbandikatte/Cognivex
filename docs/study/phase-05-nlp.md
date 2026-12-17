# Phase 05: Natural-language processing

**What was built**

* `cognivex_ml.text`: tokenisation (words, n-grams, character n-grams), **TF-IDF** (identical to
  scikit-learn), **Multinomial Naive Bayes** (identical to scikit-learn), lexicon sentiment with
  negation, **word2vec skip-gram with negative sampling**, **NMF topic modelling**, and
  rule-based **NER** with entity-level scoring.
* `apps/api/modules/text`: synthetic support tickets (600 per tenant, with typos and 5% label
  noise), a trained **ticket router** and **sentiment** model, entity extraction, PII masking,
  auto-routing of new tickets, and topic discovery.

---

## 1. The NLP pipeline

Raw text → normalise → tokenise → represent (sparse counts/TF-IDF, or dense embeddings) →
model → evaluate. Each representation choice trades interpretability for meaning:

| Representation | Captures | Misses |
|---|---|---|
| Bag of words / TF-IDF | Which distinctive words occur | Order, synonyms, negation scope |
| Character n-grams | Sub-word patterns; robust to typos | Long-range meaning |
| Word embeddings (word2vec) | Similarity of meaning ("late" ≈ "delayed") | One vector per word: no context ("bank") |
| Contextual embeddings (BERT) | Meaning in context | Cost; needs a GPU at scale |

## 2. TF-IDF

**File:** `text/vectorize.py`

\[ \text{tfidf}(t,d)=\text{tf}(t,d)\cdot\Big(\ln\frac{1+N}{1+\text{df}(t)}+1\Big) \]

Each row is then L2-normalised, so a dot product equals cosine similarity. `sublinear_tf` uses
\(1+\ln \text{tf}\): repeating a word ten times shouldn't be ten times as important.

## 3. Naive Bayes for text

**File:** `text/classify.py`

\(\log P(c\mid d)=\log P(c)+\sum_w n_{w,d}\log P(w\mid c)\), with Laplace smoothing
\(P(w\mid c)=\frac{n_{w,c}+\alpha}{n_c+\alpha|V|}\). Smoothing prevents a single unseen word
from zeroing a class. The model is fast, needs little data, and is the baseline to beat.

## 4. Word2vec: skip-gram with negative sampling

**File:** `text/embeddings.py`

For each centre word c and context word o:
\[ \mathcal L=-\log\sigma(u_o^\top v_c)-\sum_{k=1}^{K}\log\sigma(-u_{n_k}^\top v_c),\quad n_k\sim P(w)^{0.75} \]

This replaces an expensive softmax over the whole vocabulary with K+1 binary classifications.
The test builds a toy corpus where "cat", "dog" and "cow" share contexts: their vectors end up
closer to each other than to "hammer". Limitations: one vector per word type (no polysemy), and
no vectors for unseen words. FastText fixes the second problem with character n-grams;
transformers fix both.

## 5. Topic modelling

**File:** `text/topics.py`

NMF: \(V\approx WH\) with \(W,H\ge0\), using multiplicative updates. The test checks that the
reconstruction error never increases and that recognisable topics ("invoice…", "delivery…")
emerge. **LDA** is the probabilistic counterpart: each document is a Dirichlet mixture of
topics, and each topic a distribution over words.

## 6. Named-entity recognition

**File:** `text/ner.py`

Domain entities like SKUs (`HEL-0003`), order references (`EXT-5521`), money and dates have
strict formats, so regex rules are precise and need no training data. General entities need a
sequence labeller: BIO tags (`B-ORG`, `I-ORG`, `O`), classically from an HMM or CRF, today from
a fine-tuned BERT token classifier. **Entity-level F1** counts a hit only when both the span and
the label match exactly, and the test proves an off-by-one boundary counts as an error.

## 7. Sequence-to-sequence and BERT (concepts for Phase 06)

* **Seq2seq:** an encoder RNN compresses the input into a vector, and a decoder RNN generates
  the output. The fixed-size bottleneck hurts long inputs, so **attention** lets the decoder
  look back at every encoder state.
* **BERT:** a transformer *encoder* pre-trained with masked-language modelling (predict 15% of
  masked tokens) on huge corpora, then fine-tuned with a small head per task (classification,
  NER, QA). It's bidirectional, so every token sees full context. Phase 06 builds the
  transformer from scratch, and Phase 08 uses sentence-embedding models for retrieval.

## 8. Production: the ticket router

| Endpoint | Behaviour |
|---|---|
| `POST /v1/text/tickets/train` (admin) | Stratified split; TF-IDF word 1–2 grams + char 3–5 grams (typo-robust) → logistic regression; compared with scratch TF-IDF + NB; sentiment model vs lexicon; metrics stored |
| `POST /v1/text/tickets/analyse` | Category + confidence + top alternatives, `needs_human_review` if confidence < 0.6, sentiment, entities, PII-masked body |
| `POST /v1/text/tickets` | Stores the ticket with PII masked; auto-routes if a router exists, otherwise stores it unrouted |
| `GET /v1/text/topics` | NMF topics over the tenant's tickets |

**Design notes**

* **Macro-F1**, not accuracy: each category counts equally, so a weak minority class can't hide.
* **Label noise:** 5% of seed labels are random, so roughly 95% is the ceiling. Scores near 100%
  would point to leakage.
* **Human in the loop:** low-confidence predictions are flagged instead of being silently
  routed.

**Actual results (Helio, 450 train / 150 test tickets):**

| Task | Model | Macro-F1 |
|---|---|---|
| Routing | TF-IDF (word + char) → logistic regression | **0.954** |
| Routing | Scratch TF-IDF → scratch Multinomial NB | **0.954** |
| Sentiment | TF-IDF → logistic regression | 0.979 |
| Sentiment | Lexicon baseline | 0.507 |

Both routers sit at the ~95% label-noise ceiling. The simple baseline is as good as the
"production" model here, which is common on short, templated text. The sentiment score is
**optimistic**, because synthetic sentiment comes from a small set of closing phrases. Real
tickets would need real labelled data. NMF found account / defect / billing / delivery topics,
with one artifact: "hel", the SKU prefix, leaks in as a topic word. A domain stop-list or entity
masking before topic modelling would fix it.

## 9. Interview questions

1. Compute the TF-IDF of a word that appears in every document. Why is it (almost) zero?
2. Why does Naive Bayes need smoothing? What happens to a class when you remove it?
3. Explain negative sampling. Why sample proportionally to frequency^0.75?
4. Why do character n-grams help with typos? What's the cost?
5. Entity-level vs token-level NER evaluation: which is stricter, and why does it matter?
6. Your router scores 99.9% on the test set. List three things you would check.
7. When would you pick a fine-tuned BERT over TF-IDF + logistic regression? Consider data,
   latency and cost.
8. What are LDA's assumptions? How does NMF differ?
