# Phase 06: Transformers and LLMs

**What was built**

* `cognivex_ml.lm` (NumPy): **byte-level BPE** tokenizer, **scaled dot-product attention**, causal
  masking, multi-head self-attention with a **KV cache**, **sinusoidal** and **RoPE** positions,
  **sampling** (temperature, top-k, top-p), **int8 quantisation**, and **distillation** and **DPO**
  losses.
* `apps/api/modules/llm` (PyTorch): a **tiny GPT** (about 129k params) pre-trained per tenant on
  its ticket corpus with the scratch BPE, **LoRA** adapters with weight merging, and seeded
  generation endpoints.

---

## 1. Tokenisation: byte-level BPE

**File:** `lm/bpe.py`

1. Start from the 256 byte values, so any UTF-8 string, emoji included, is encodable and there's
   no `<unk>`.
2. Pre-split text into word-ish chunks (merges never cross chunk boundaries).
3. Repeat: count adjacent pairs (weighted by chunk frequency), merge the most frequent pair into
   a new id, and record the merge.
4. Encode by applying the merges in **the order they were learned**.

Special tokens such as `<|endoftext|>` are matched before BPE and get reserved ids.

**Trade-offs.** A larger vocabulary gives shorter sequences (attention is \(O(n^2)\)), but a
larger embedding/output matrix and rarer tokens with weaker estimates. On the ticket corpus a
384-token vocabulary gives about **1.85 characters per token**.

## 2. Attention

**File:** `lm/attention.py`

\[ \text{Attention}(Q,K,V)=\text{softmax}\!\Big(\frac{QK^\top}{\sqrt{d_k}}+M\Big)V \]

* \(\sqrt{d_k}\): if q and k have unit-variance entries, \(q\cdot k\) has variance \(d_k\).
  Dividing keeps the logits near unit scale, so the softmax doesn't saturate and the gradients
  survive.
* **Causal mask** \(M_{ij}=-\infty\) for \(j>i\). After the softmax, those weights are exactly
  0. This lets one forward pass train every position in parallel.
* **Multi-head:** h heads of size d/h, each learning a different relation (syntax,
  coreference…). The cost is the same as one big head.
* Complexity: \(O(n^2 d)\) time and \(O(n^2)\) memory per layer. That is why long context is
  expensive, and why FlashAttention (tiling, never materialising the n×n matrix) matters.

The test checks that our attention equals `torch.nn.functional.scaled_dot_product_attention`
to 1e-10.

## 3. Positional information

Attention is permutation-invariant: shuffle the tokens and you get shuffled outputs. Order has
to be injected.

* **Sinusoidal:** \(PE_{p,2i}=\sin(p/10000^{2i/d})\) and \(PE_{p,2i+1}=\cos(\cdot)\), added to
  the embeddings.
* **Learned absolute** (GPT-2 and our tiny GPT): an embedding per position. It can't
  extrapolate past `block_size`.
* **RoPE:** rotate each (even, odd) pair of q/k by angle \(p\,\theta_i\). Because rotations
  compose, \(\langle R_m q, R_n k\rangle=\langle q, R_{n-m}k\rangle\), so the score depends only
  on the **relative offset**. The test proves score(3,1) = score(10,8).

## 4. Decoder-only models and the KV cache

GPT = token embedding + position, then N × [pre-LayerNorm → causal attention → residual,
pre-LayerNorm → MLP → residual], then final LayerNorm and an output projection (weight-tied to
the embedding). It's trained with next-token cross-entropy.

**KV cache:** at generation step t, the keys and values of earlier tokens never change. Cache
them, and compute q/k/v only for the new token. Per-step work drops from \(O(t^2)\) to
\(O(t)\), at a memory cost of \(2 \times \text{layers} \times t \times d\) per sequence. That
cost is the main constraint on serving batch size, and the reason for multi-query/grouped-query
attention. The test shows token-by-token cached outputs equal a full recompute to 1e-12.

## 5. Sampling

**File:** `lm/sampling.py`

| Method | Effect |
|---|---|
| Greedy | Deterministic, prone to loops |
| Temperature T | logits / T. T<1 is sharper, T>1 more diverse |
| Top-k | Keep only the k best tokens |
| Top-p (nucleus) | Keep the smallest set with cumulative probability ≥ p; adapts to confidence |

## 6. Fine-tuning: LoRA and QLoRA

**File:** `modules/llm/gpt.py`

\(W' = W + \frac{\alpha}{r}BA\), where W is frozen, \(A\in\mathbb R^{r\times k}\) and
\(B\in\mathbb R^{d\times r}\), with B initialised to 0. That initialisation makes the adapted
model **identical to the base at step 0** (tested). After training, `merged()` folds BA into W,
so inference has no extra latency (tested to match). **QLoRA** keeps the frozen base in 4-bit
NF4 and back-propagates through it into the LoRA weights, which lets a 65B model be fine-tuned
on one GPU.

## 7. Compression and alignment

**File:** `lm/compression.py`

* **Quantisation:** symmetric per-channel int8, error ≤ scale/2 per weight (tested), 4× smaller
  than fp32. An outlier only damages its own row's precision (tested). Production schemes
  (GPTQ, AWQ) use calibration data to protect the important weights.
* **Distillation:** \(T^2\,\mathrm{KL}(p_T^{teacher}\|p_T^{student})\). Soft targets carry
  "which wrong answers are close", so a small student learns more per example.
* **Preference optimisation (DPO):**
  \(-\log\sigma\big(\beta[(\log\pi(y_w)-\log\pi_{ref}(y_w))-(\log\pi(y_l)-\log\pi_{ref}(y_l))]\big)\).
  It is equivalent to RLHF with an implicit reward, with no reward model and no PPO. When the
  policy equals the reference, the loss is ln 2 (tested).

## 8. Production: tiny GPT in Cognivex

| Endpoint | Behaviour |
|---|---|
| `POST /v1/llm/pretrain` (admin) | Train BPE + GPT on the tenant's tickets (90/10 split by document); report val loss/perplexity vs unigram baseline; versioned in the model store |
| `POST /v1/llm/generate` (analyst+) | Seeded temperature/top-k generation; returns model version and a warning that this is a toy model |

**Actual results (Helio, 400 steps, CPU, about 15 s including LoRA):**

| Metric | Value |
|---|---|
| Parameters | 128,768 |
| Val loss / perplexity | 0.631 / 1.88 |
| Unigram baseline val loss | 4.73 |
| LoRA on billing: val loss before → after | 0.709 → 0.654, training 2.33% of parameters |

Sample: *"The courier says"* → *" EXT-36823 was delivered but nothing reached our site. Great
service otherwis"*.

**Honest reading.** A perplexity of 1.9 is low because the synthetic tickets come from a few
templates: the model mostly memorised template structure. It would score far worse on real
text. The point is the mechanics (tokeniser, causal LM, train/val discipline, adapters), not a
useful assistant. Phase 07 routes real generation to proper models behind a gateway.

## 9. Interview questions

1. Why divide by \(\sqrt{d_k}\)? What happens to gradients without it?
2. Derive why RoPE gives relative-position scores.
3. Compute the KV-cache size for 32 layers, d=4096, 8k tokens in fp16. How does GQA reduce it?
4. Why initialise LoRA's B to zero, not A? What would go wrong if both were random?
5. Byte-level BPE vs WordPiece vs SentencePiece-unigram: how do they differ?
6. Top-p = 0.9 on a very confident vs a very uncertain distribution: how many tokens survive?
7. Why per-channel rather than per-tensor quantisation? What do GPTQ/AWQ add?
8. DPO vs PPO-based RLHF: what does DPO avoid, and what does it assume?
9. Your tiny model has perplexity 1.9. Why shouldn't you be impressed?
