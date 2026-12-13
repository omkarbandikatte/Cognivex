# AI Engineering Curriculum

This is the authoritative learning plan for Cognivex. Every submodule follows the **mandatory
learning cycle** (intuition → theory/maths → internals → from-scratch build → independent
exercises → code review → production implementation → integration → tests/evaluation →
walkthrough and assessment). Completion gates are in
[MODULE_ACCEPTANCE_CRITERIA.md](MODULE_ACCEPTANCE_CRITERIA.md). Status is tracked in
[LEARNING_PROGRESS.md](LEARNING_PROGRESS.md).

## How to read this document

- **[Core]**: required for mastery. It is never skipped silently. If it is deferred, the
  deferral is recorded with a reason.
- **[Optional]**: specialist depth. It is offered when it serves a goal and can be skipped
  without blocking the gate.
- **Outcomes** are written so that they can be tested. Each one starts with a verb you can be
  examined on (derive, implement, explain, predict, debug, measure, choose, defend).
- **Scratch** is what you implement by hand. **Prod** is the library or tooling version.
  **Cognivex** is how the work lands in the platform.
- **Threads** run through every phase and are assessed in every phase:
  - **T-SEC** (security)
  - **T-TEST** (testing and evaluation)
  - **T-OPS** (reproducibility, tracking and observability)
  - **T-SD** (system design trade-offs)
  - **T-GIT** (version control)

## Phase map

| Phase | Title | Depends on | Cognivex feature |
|---|---|---|---|
| 00 | Orientation, tooling and diagnostic | — | Repository, docs, environment |
| 01 | Programming, data and mathematical foundations | 00 | F1 platform core |
| 02 | Data engineering | 01 | F2 ingestion and data quality |
| 03 | Classical machine learning | 01, 02 | F3 business insights |
| 04 | Deep learning | 03 | F4 neural models |
| 05 | Natural language processing | 03, 04 | F5 text analytics |
| 06 | Transformers and LLMs | 04, 05 | F6 Helio-GPT and fine-tuned SLM |
| 07 | Generative AI engineering | 06 | F7 LLM gateway |
| 08 | Retrieval-augmented generation | 05, 07 | F8 knowledge base |
| 09 | Computer vision and multimodal | 04, 06 | F9 document and image intelligence |
| 10 | Audio and speech | 04, 06 | F10 meeting intelligence |
| 11 | Agentic AI | 07, 08 | F11 agents, MCP |
| 12 | Reinforcement learning | 01, 04 | F12 adaptive routing, RL lab |
| 13 | MLOps and LLMOps | 03 onwards (threaded) | F13 registry, serving, monitoring |
| 14 | AI security and responsible AI | all (threaded) | F14 guardrails, red-team suite |
| 15 | AI system design and Azure | all (threaded) | F15 cloud deployment |
| 16 | Capstone and comprehensive examination | all | Integrated platform |

Phases 13–15 are **also threaded**: their basics start in Phase 01 (tests, CI, Docker, secrets,
tracking). The dedicated phase brings depth and turns the platform into a production system.

---

## Phase 00 — Orientation, tooling and diagnostic

**Goal:** a reproducible environment, a shared vocabulary for the project, and a verified
picture of your current knowledge.
**Prerequisites:** none.

| ID | Submodule | Outcomes |
|---|---|---|
| 0.1 [Core] | Project documentation and workflow | Explain the learning cycle, mastery gate and Git workflow. Navigate the docs. |
| 0.2 [Core] | Git and GitHub fundamentals (practical, interview-level) | Use the daily loop (clone, status, add, commit, push, pull); branch, switch and merge, explaining fast-forward vs merge commit; read conflict markers and resolve a conflict in an editor; use stash, log and diff; open a PR, respond to review and maintain .gitignore. Internals are out of scope. |
| 0.3 [Core] | Shell and environment management | Use zsh, PATH and environment variables. Create a reproducible Python env with `uv` (lockfile). Explain why system Python is not used. |
| 0.4 [Core] | Diagnostic assessment | Complete the diagnostic. Gaps are recorded and the Phase 01 emphasis is adjusted. |

---

## Phase 01 — Programming, data and mathematical foundations

**Goal:** fluent typed Python, testing and debugging, algorithmic reasoning, numerical
computing, SQL, and the mathematics every later phase relies on. You also build the first
slice of the platform core.
**Prerequisites:** Phase 00.
**Cognivex feature:** F1. A FastAPI service with tenants, users, health checks and a typed
data-access layer over PostgreSQL. It ships a "revenue trend" endpoint powered by your
from-scratch regression.

### 1.1 [Core] Python language internals and idioms
- Topics: object model, mutability, references, scopes and closures, iterators/generators,
  comprehensions, decorators, context managers, dataclasses, exceptions, modules/packages,
  `asyncio` basics, the GIL and its consequences.
- Outcomes: predict output for aliasing, mutable-default and closure-capture puzzles. Write a
  generator pipeline and a context manager from scratch. Explain when `async` helps
  (I/O-bound work) and when it does not (CPU-bound work).
- Exercises: a lazy CSV reader with a generator; a `@retry` decorator with backoff; a timing
  context manager.

### 1.2 [Core] Typing and code quality
- Topics: type hints, generics, `Protocol`, `TypedDict`, `Literal`, `Final`, mypy strict mode,
  Pydantic v2 models and validation, ruff lint and format.
- Outcomes: type a module so it passes `mypy --strict`. Explain structural vs nominal typing.
  Explain where Pydantic validation should run (at trust boundaries).
- Exercises: type and validate a `Tenant`/`User` domain model; fix a set of seeded type errors.

### 1.3 [Core] Testing and debugging
- Topics: pytest, fixtures, parametrisation, mocking and its dangers, property-based testing
  (Hypothesis), coverage, the test pyramid, `pdb`/`breakpoint()`, logging, profiling (cProfile,
  py-spy), reading tracebacks, bisecting.
- Outcomes: write unit and property tests for a pure function. Use a debugger to find a seeded
  bug. Profile and explain a hotspot.
- Exercises: test-driven implementation of a moving-average function; debug a broken data
  loader with `breakpoint()`.

### 1.4 [Core] Data structures, algorithms and complexity
- Topics: Big-O (time and space), amortised analysis, arrays, hash maps, heaps, trees, tries,
  graphs, BFS/DFS, sorting, binary search, two pointers, dynamic programming, top-k with heaps.
- Outcomes: state and justify complexity for any function you write. Implement a heap-based
  top-k and an LRU cache. Explain why hash tables are O(1) on average.
- Exercises: LRU cache (later reused for LLM response caching), top-k nearest by brute force
  (later the baseline for vector search), an edit-distance DP.

### 1.5 [Core] NumPy and vectorisation
- Topics: ndarray memory layout, strides, dtypes, broadcasting rules, views vs copies,
  vectorisation vs loops, `einsum`, random generators and seeding.
- Outcomes: predict broadcast result shapes. Explain the view/copy behaviour of slicing.
  Vectorise a loop for a measured ≥10× speedup.
- Exercises: pairwise distance matrix without loops; benchmark a loop against the vectorised
  version.

### 1.6 [Core] pandas
- Topics: Series/DataFrame, indexes, `groupby`/`agg`/`transform`, joins, reshaping, time
  series indexing and resampling, missing values, categorical dtypes, method chaining,
  performance pitfalls; Polars as an alternative.
- Outcomes: answer analytical questions with `groupby` and window operations. Explain the
  `SettingWithCopy` behaviour and how copy-on-write changes it.
- Exercises: monthly revenue per customer segment; rolling 7-day order volume.

### 1.7 [Core] SQL and PostgreSQL
- Topics: relational model, normalisation, keys and constraints, joins, aggregation, window
  functions, CTEs, indexes (B-tree, GIN), `EXPLAIN ANALYZE`, transactions and isolation levels,
  SQL injection and parameterisation, SQLAlchemy 2.0 ORM and Core, Alembic migrations.
- Outcomes: write window-function queries (running totals, rank within group). Read a query
  plan and add an index that measurably helps. Explain the ACID properties and one isolation
  anomaly.
- Exercises: design the Helio schema (customers, products, orders, order_lines); write ten
  graded analytical queries.

### 1.8 [Core] Linear algebra
- Topics: vectors, norms, dot product and cosine similarity, matrices as linear maps, matrix
  multiplication, rank, inverse and pseudo-inverse, orthogonality, projections, eigenvalues and
  eigenvectors, SVD, positive definiteness.
- Outcomes: derive the projection of a vector onto a subspace. Explain SVD geometrically. Compute
  cosine similarity by hand for small vectors. Connect SVD to PCA (used in 3.9) and to low-rank
  adaptation (used in 6.10).
- Scratch: power iteration for the dominant eigenvector, checked against `np.linalg.eig`.

### 1.9 [Core] Calculus and automatic differentiation
- Topics: derivatives, partial derivatives, gradients, Jacobians, the chain rule, Taylor
  expansion, convexity, computational graphs, forward vs reverse mode autodiff.
- Outcomes: differentiate MSE and logistic loss by hand. Verify gradients numerically with
  finite differences. Explain why reverse mode suits functions with many inputs and a scalar
  output.
- Scratch: a gradient checker using central differences.

### 1.10 [Core] Probability
- Topics: random variables, distributions (Bernoulli, binomial, Poisson, Gaussian, categorical),
  expectation and variance, joint/conditional/marginal probability, Bayes' theorem,
  independence, law of large numbers, central limit theorem, maximum likelihood estimation;
  information theory (entropy, cross-entropy, KL divergence).
- Outcomes: solve Bayes problems (base-rate fallacy). Derive the MLE for Bernoulli and Gaussian
  parameters. Show that minimising cross-entropy is equivalent to maximising likelihood.
- Scratch: a CLT simulation; an entropy/KL calculator with tests.

### 1.11 [Core] Statistics and experimentation
- Topics: descriptive statistics, sampling, confidence intervals, bootstrap, hypothesis tests
  (t-test, chi-squared), p-values and their misuse, multiple comparisons, effect size, power,
  A/B test design, correlation vs causation.
- Outcomes: compute a bootstrap confidence interval. Design an A/B test with a power
  calculation. Explain what a p-value is and what it is not.
- Exercises: compare two pricing strategies on synthetic data; report an effect size with a CI.

### 1.12 [Core] Numerical stability
- Topics: floating point (IEEE 754), machine epsilon, overflow/underflow, catastrophic
  cancellation, log-sum-exp, stable softmax and sigmoid, conditioning, float16/bfloat16
  trade-offs.
- Outcomes: implement a stable softmax and log-sum-exp, and show the naive versions failing.
  Explain why bfloat16 is preferred for training.

### 1.13 [Core] Optimisation and gradient descent
- Topics: loss landscapes, batch/mini-batch/stochastic GD, learning rate and divergence,
  momentum, RMSProp, Adam, convergence on convex problems, feature scaling and conditioning.
- Outcomes: implement linear regression with the normal equation and with gradient descent in
  NumPy, and get matching parameters (tolerance 1e-4). Explain how feature scaling affects
  convergence speed.
- Scratch: GD, momentum and Adam optimisers compared on the same problem, with loss curves.

### 1.14 [Core] Platform core foundations
- Topics: HTTP, REST design, FastAPI (dependency injection, routing, async), Pydantic request
  and response contracts, OpenAPI, configuration with `pydantic-settings`, structured logging,
  Docker basics, Docker Compose, Makefile tasks, pre-commit, GitHub Actions CI (lint, types,
  tests).
- Outcomes: explain the request lifecycle in FastAPI. Build a typed CRUD API with tests that
  use a real Postgres test database. Write a multi-stage Dockerfile and explain each layer. CI
  runs green.
- Cognivex: `apps/api` skeleton with `/health`, tenants and users (no auth yet), and
  `/insights/revenue-trend` backed by the 1.13 regression.
- **T-SEC:** secrets via environment variables only; parameterised queries; dependency pinning.

### 1.15 [Optional] Advanced foundations
- Matrix calculus identities, constrained optimisation and Lagrange multipliers, convex duality,
  Numba/Cython, Rust extensions for Python.

**Phase 01 cumulative review:** mixed problem set, an unassisted coding challenge (vectorised
k-NN plus tests) and a mock interview.

---

## Phase 02 — Data engineering

**Goal:** reliable, validated and reproducible data pipelines, both batch and streaming.
**Prerequisites:** 1.5–1.7, 1.11, 1.14.
**Cognivex feature:** F2. An ingestion service that turns uploaded CSV/JSON/Parquet files and an
event stream into validated warehouse tables, with data quality reports per tenant.

### 2.1 [Core] Data sources and ingestion
- Topics: file formats (CSV, JSON, Parquet, Arrow), row vs columnar storage, encodings, schema
  inference risks, API ingestion (pagination, rate limits, retries, idempotency), incremental
  loads and change data capture concepts.
- Outcomes: explain why Parquet is faster for analytics than CSV, and measure it. Build an
  idempotent incremental loader.
- Scratch: a synthetic Helio data generator (seeded and reproducible) and a chunked CSV loader.

### 2.2 [Core] Exploratory data analysis
- Topics: univariate and bivariate analysis, distributions, outliers, correlation, target
  leakage signals, visualisation with matplotlib/seaborn.
- Outcomes: produce an EDA report that identifies at least five data issues and their business
  impact.

### 2.3 [Core] Data cleaning and validation
- Topics: missing data mechanisms (MCAR/MAR/MNAR), imputation, deduplication, type coercion,
  unit and time-zone normalisation, validation contracts (Pydantic for records,
  Pandera/Great Expectations-style for frames), quarantine tables.
- Outcomes: explain why the missingness mechanism affects bias. Write declarative validation
  rules. Route bad rows to quarantine with reasons.

### 2.4 [Core] Feature engineering
- Topics: scaling, encoding (one-hot, ordinal, target encoding and its leakage risk), date and
  time features, lags and rolling windows, aggregation features, text and interaction features,
  feature stores (concept).
- Outcomes: build point-in-time-correct features. Demonstrate and fix a leakage bug.

### 2.5 [Core] ETL/ELT pipelines and orchestration
- Topics: ETL vs ELT, DAGs, idempotency, backfills, partitioning, data lineage, orchestration
  options (cron, Prefect, Dagster, Airflow) and when each is justified.
- Outcomes: build a re-runnable pipeline with partitioned outputs. Explain how to backfill a
  month safely.
- Prod: Prefect or Dagster (chosen in-module, with the trade-offs explained); DuckDB for local
  analytics.

### 2.6 [Core] Batch vs streaming
- Topics: event time vs processing time, windows (tumbling, sliding, session), watermarks,
  delivery semantics (at-most/at-least/exactly once), backpressure, idempotent consumers.
- Scratch: a Python streaming simulator with windowed aggregation and late events.
- Prod: Redis Streams first. Kafka (via Docker) only in 2.7, if the module goal justifies it.

### 2.7 [Optional] Spark and Kafka
- Spark (PySpark local mode): partitions, shuffles, lazy evaluation, Spark SQL. Kafka: topics,
  partitions, consumer groups, offsets. Justification exercise: when the platform would need
  them, with a measured comparison against DuckDB/Redis at our scale.

### 2.8 [Core] Data versioning and governance
- Topics: DVC for datasets, data contracts, PII classification, retention, lineage metadata.
- Outcomes: reproduce an earlier dataset version exactly. Tag PII columns and mask them in
  non-production copies.
- **T-SEC:** CSV/formula injection, upload size limits, file-type validation, path traversal.

---

## Phase 03 — Classical machine learning

**Goal:** model, evaluate and explain tabular and time-series problems correctly, avoiding
leakage and overfitting.
**Prerequisites:** Phase 01 (maths), Phase 02.
**Cognivex feature:** F3. Business insights: sales forecasting, churn prediction, customer
segmentation, transaction anomaly detection, product recommendations, all with explanations.

### 3.1 [Core] The ML workflow and evaluation discipline
- Topics: problem framing, baselines, train/validation/test splits, cross-validation (k-fold,
  stratified, group, time-series), bias–variance trade-off, under/overfitting, leakage taxonomy.
- Outcomes: choose the correct CV scheme for a given dataset and justify it. Find the leakage in
  three seeded pipelines.

### 3.2 [Core] Linear and regularised regression
- Topics: OLS derivation, assumptions, residual analysis, polynomial features, ridge (L2), lasso
  (L1), elastic net, the geometric and Bayesian views of regularisation; metrics (MAE, RMSE,
  MAPE, R²).
- Scratch: ridge regression in closed form and with GD.
- Outcomes: derive the ridge solution. Explain why L1 produces sparsity.

### 3.3 [Core] Logistic regression and classification metrics
- Topics: sigmoid, log-loss derivation, decision boundaries, softmax/multinomial regression,
  class imbalance (weights, resampling), metrics (precision, recall, F1, ROC-AUC, PR-AUC, log
  loss), threshold selection with business costs.
- Scratch: logistic regression with GD and regularisation.
- Outcomes: derive the gradient of the log loss. Explain why PR-AUC is preferred under heavy
  class imbalance.

### 3.4 [Core] Decision trees
- Topics: impurity (Gini, entropy), information gain, greedy splitting, depth and pruning,
  variance of trees, handling categorical features.
- Scratch: a CART classifier from scratch.

### 3.5 [Core] Ensembles
- Topics: bagging, random forests, out-of-bag error, boosting, gradient boosting derivation
  (functional gradient descent), XGBoost/LightGBM/CatBoost internals (histogram splits,
  regularisation, leaf-wise growth), stacking.
- Scratch: gradient boosting for regression using your tree from 3.4.
- Outcomes: explain why boosting reduces bias and bagging reduces variance.

### 3.6 [Core] SVM, KNN and Naive Bayes
- Topics: maximum-margin classifiers, hinge loss, soft margin, kernels and the kernel trick;
  KNN, distance metrics and the curse of dimensionality; Naive Bayes (Gaussian, multinomial),
  the independence assumption, Laplace smoothing.
- Scratch: KNN (vectorised) and multinomial Naive Bayes.

### 3.7 [Core] Calibration and thresholding
- Topics: reliability diagrams, Brier score, Platt scaling, isotonic regression, expected
  calibration error, cost-sensitive decisions.
- Outcomes: measure and improve ECE for the churn model.

### 3.8 [Core] Hyperparameter tuning
- Topics: grid, random and Bayesian search (Optuna), nested CV, early stopping, search budgets.
- Outcomes: explain why random search beats grid search in high dimensions. Run nested CV
  correctly.

### 3.9 [Core] Unsupervised learning: clustering and dimensionality reduction
- Topics: k-means (Lloyd's algorithm, k-means++, choosing k), hierarchical clustering, DBSCAN,
  Gaussian mixtures and EM (intuition), silhouette score; PCA derivation via SVD, explained
  variance, t-SNE and UMAP (and their pitfalls).
- Scratch: k-means and PCA (via SVD).
- Cognivex: customer segmentation.

### 3.10 [Core] Anomaly detection
- Topics: statistical methods (z-score, IQR, robust MAD), isolation forest, local outlier factor,
  one-class SVM, evaluation with scarce labels, alert fatigue.
- Cognivex: transaction anomaly alerts.

### 3.11 [Core] Time-series forecasting
- Topics: decomposition, stationarity, autocorrelation, naive and seasonal-naive baselines,
  exponential smoothing, ARIMA (intuition), gradient boosting with lag features, backtesting with
  rolling origin, prediction intervals; Prophet/statsforecast trade-offs.
- Cognivex: sales forecasting with backtested metrics against seasonal-naive.

### 3.12 [Core] Recommender systems
- Topics: popularity baselines, content-based filtering, collaborative filtering (user/item
  similarity), matrix factorisation (ALS/SGD), implicit feedback, cold start, ranking metrics
  (precision@k, recall@k, NDCG, MAP).
- Scratch: matrix factorisation with SGD.
- Cognivex: "customers also order" recommendations.

### 3.13 [Core] Explainability
- Topics: global vs local explanations, permutation importance, partial dependence and ICE, SHAP
  (Shapley values, TreeSHAP), LIME, the limits of explanations, explaining to non-experts.
- Outcomes: compute exact Shapley values for a three-feature toy model by hand.

### 3.14 [Core] Production classical ML
- Topics: scikit-learn pipelines and ColumnTransformer, custom transformers, model persistence
  (joblib and its security risk), inference APIs, batch scoring.
- Cognivex: the `/insights/*` endpoints serve forecasts, churn risk, segments, anomalies and
  recommendations, with explanations.

### 3.15 [Optional] Specialist classical ML
- Survival analysis (churn timing), causal inference and uplift modelling, Bayesian methods
  (PyMC), conformal prediction, learning to rank.

**Phase 03 cumulative review:** an end-to-end Kaggle-style problem done unassisted, a leakage
hunt and a mock interview.

---

## Phase 04 — Deep learning

**Goal:** understand neural networks from the computational graph upwards, then train them
efficiently in PyTorch on Apple Silicon (MPS) or CPU.
**Prerequisites:** 1.8–1.13, Phase 03.
**Cognivex feature:** F4. A tabular MLP baseline, a document-image classifier (CNN, transfer
learning), a sequence forecaster (LSTM/GRU) and autoencoder-based anomaly detection.

### 4.1 [Core] Perceptron and the multilayer perceptron
- Topics: the perceptron learning rule and its limits (XOR), activations (sigmoid, tanh, ReLU,
  GELU), universal approximation (intuition), forward pass.
### 4.2 [Core] Backpropagation and autograd
- Scratch: a scalar autograd engine (micrograd-style), then a vectorised NumPy MLP with manual
  backward passes, verified against finite differences.
- Outcomes: derive backprop for a two-layer network with softmax cross-entropy, including the
  simplification `softmax − one_hot`.
### 4.3 [Core] Loss functions
- MSE, MAE, Huber, binary and categorical cross-entropy, focal loss, contrastive and triplet
  losses; their probabilistic interpretation.
### 4.4 [Core] Optimisers and learning-rate schedules
- SGD, momentum, Nesterov, AdaGrad, RMSProp, Adam and AdamW (decoupled weight decay), warm-up,
  cosine decay, gradient clipping.
### 4.5 [Core] Initialisation and normalisation
- Vanishing and exploding gradients, Xavier/He initialisation derivation, BatchNorm, LayerNorm,
  RMSNorm, residual connections.
### 4.6 [Core] Regularisation and generalisation
- Weight decay, dropout, data augmentation, early stopping, label smoothing, double descent
  (awareness).
### 4.7 [Core] PyTorch internals and training engineering
- Tensors, autograd graph, `nn.Module`, `Dataset`/`DataLoader`, devices (MPS/CPU), mixed
  precision, checkpointing, seeding and determinism, debugging training (overfit one batch,
  gradient norms), profiling.
### 4.8 [Core] Convolutional neural networks
- Convolution maths, padding/stride, receptive field, pooling, classic architectures (LeNet,
  VGG, ResNet); scratch: a 2D convolution in NumPy checked against PyTorch.
### 4.9 [Core] Recurrent networks: RNN, LSTM, GRU
- BPTT, vanishing gradients, gating equations, sequence-to-one and sequence-to-sequence models;
  scratch: an LSTM cell forward pass.
### 4.10 [Core] Autoencoders
- Undercomplete and denoising autoencoders, the VAE (ELBO, reparameterisation trick);
  reconstruction-error anomaly detection.
### 4.11 [Core] Generative adversarial networks
- The minimax objective, training instabilities, mode collapse; a small DCGAN on a toy dataset.
### 4.12 [Core] Transfer learning and fine-tuning
- Feature extraction vs fine-tuning, layer freezing, discriminative learning rates, domain
  shift; Cognivex document-type classifier on a pretrained small CNN.
### 4.13 [Optional] Deep learning depth
- Graph neural networks, neural ODEs, mixture of experts, Bayesian deep learning, JAX.

---

## Phase 05 — Natural language processing

**Goal:** represent and model text, from counts to contextual embeddings.
**Prerequisites:** Phase 03, 4.1–4.9.
**Cognivex feature:** F5. Support-ticket routing, feedback sentiment, entity extraction from
documents and topic discovery in customer feedback.

### 5.1 [Core] Text preprocessing and tokenisation
- Unicode normalisation, word/character/subword tokenisation, stemming vs lemmatisation,
  language detection; the pitfalls of stop-word removal.
### 5.2 [Core] Bag-of-words and TF-IDF
- Scratch: a TF-IDF vectoriser; cosine search; a linear classifier for ticket routing as the
  baseline.
### 5.3 [Core] Word embeddings
- Distributional hypothesis, word2vec (skip-gram with negative sampling) derivation, GloVe,
  FastText subwords, analogy evaluation; scratch: skip-gram in PyTorch on a small corpus.
### 5.4 [Core] Sentiment analysis
- Lexicon baseline vs supervised models, handling negation and sarcasm, evaluation with
  imbalanced classes.
### 5.5 [Core] Named entity recognition
- BIO tagging, sequence labelling, CRF intuition, spaCy pipelines, entity-level F1 evaluation.
### 5.6 [Core] Topic modelling
- LDA (generative story, intuition for Gibbs sampling/variational inference), NMF, embedding
  clustering (BERTopic-style), measuring coherence.
### 5.7 [Core] Sequence-to-sequence and attention (bridge to Phase 06)
- Encoder–decoder RNNs, teacher forcing, Bahdanau/Luong attention, beam search; scratch: a small
  seq2seq model with attention.
### 5.8 [Core] BERT and contextual embeddings
- Masked language modelling, WordPiece, [CLS] pooling, fine-tuning for classification and NER,
  sentence embeddings (SBERT, contrastive training).
### 5.9 [Optional] Advanced NLP
- Coreference, relation extraction, multilingual models, text summarisation metrics (ROUGE,
  BERTScore).

---

## Phase 06 — Transformers and LLMs

**Goal:** build a decoder-only transformer from scratch, and understand how modern LLMs are
trained, adapted, compressed and served.
**Prerequisites:** Phase 04, Phase 05.
**Cognivex feature:** F6. "Helio-GPT", a tiny GPT trained on Helio's text corpus, plus a small
open LLM fine-tuned with LoRA for ticket summarisation.

### 6.1 [Core] Tokenisation: BPE and friends
- Scratch: a byte-level BPE trainer and encoder/decoder, round-trip tested; WordPiece, Unigram
  and SentencePiece compared; how tokenisation affects cost and multilingual fairness.
### 6.2 [Core] Self-attention
- Scaled dot-product attention derivation (why divide by √dₖ), multi-head attention, complexity
  O(n²d); scratch in NumPy, then PyTorch.
### 6.3 [Core] Positional information
- Sinusoidal, learned and relative encodings, RoPE (rotation maths), ALiBi, context-length
  extension.
### 6.4 [Core] Masking and the decoder-only architecture
- Causal masks, padding masks, pre-norm transformer blocks, residual stream, feed-forward and
  SwiGLU layers, weight tying.
### 6.5 [Core] Small-scale pretraining
- Next-token objective, data pipeline, perplexity, scaling laws (intuition), training a
  ~10M-parameter GPT on MPS/CPU with loss curves.
### 6.6 [Core] Decoding and sampling
- Greedy, beam, temperature, top-k, top-p, repetition penalties, constrained decoding.
### 6.7 [Core] Inference efficiency: KV cache
- KV-cache derivation, memory maths, prefill vs decode phases, batching, speculative decoding
  (concept), FlashAttention (concept); scratch: add a KV cache to your GPT and measure the
  speedup.
### 6.8 [Core] Using pretrained LLMs
- Hugging Face Transformers internals (config, tokenizer, model, generate), chat templates,
  model cards and licences, MLX/llama.cpp on Apple Silicon.
### 6.9 [Core] Fine-tuning
- Full fine-tuning vs parameter-efficient fine-tuning, instruction tuning, dataset formatting,
  catastrophic forgetting, evaluation before and after.
### 6.10 [Core] LoRA and QLoRA
- Low-rank update maths (ΔW = BA), rank and alpha, which layers to adapt, merging adapters;
  QLoRA (4-bit NF4, double quantisation). Scratch: a LoRA layer.
### 6.11 [Core] Quantisation
- Symmetric/asymmetric int8, per-channel scales, GPTQ/AWQ (concept), GGUF formats,
  accuracy-vs-size-vs-latency measurement.
### 6.12 [Core] Distillation
- Soft targets, temperature, the KL objective, sequence-level distillation.
### 6.13 [Core] Preference optimisation
- RLHF pipeline overview (SFT → reward model → PPO), DPO derivation from the Bradley–Terry model,
  ORPO/KTO (awareness), reward hacking; a small DPO run (or a measured feasibility study if the
  hardware limit is reached).
### 6.14 [Optional] Advanced LLM internals
- Mixture of experts, state-space models (Mamba), long-context techniques, mechanistic
  interpretability basics.

---

## Phase 07 — Generative AI engineering

**Goal:** build reliable, observable, cost-controlled applications on top of LLMs.
**Prerequisites:** Phase 06.
**Cognivex feature:** F7. The **LLM gateway**: one provider-agnostic interface (local Ollama/MLX
by default; paid APIs only with approval) with structured outputs, tool calling, streaming,
routing, fallbacks, caching, budgets and an evaluation harness.

### 7.1 [Core] Prompting fundamentals
- Instructions, roles, few-shot examples, chain-of-thought (and when not to use it), delimiters,
  prompt templates and versioning.
### 7.2 [Core] Context engineering
- Context-window budgeting, ordering effects ("lost in the middle"), summarisation and
  compression, system prompt design, dynamic context assembly.
### 7.3 [Core] Structured outputs
- JSON schema, Pydantic validation, constrained/grammar decoding, repair loops, failure rates
  measured.
### 7.4 [Core] Tool and function calling
- Tool schemas, argument validation, execution sandboxing, error feedback to the model.
### 7.5 [Core] Streaming
- Server-sent events, token streaming through FastAPI, cancellation, partial structured output.
### 7.6 [Core] Model routing and fallbacks
- Routing by task, cost or latency; retries with backoff, circuit breakers, timeouts, graceful
  degradation.
### 7.7 [Core] Caching and cost control
- Exact vs semantic caches, prompt caching, token accounting, per-tenant budgets and rate
  limits.
### 7.8 [Core] LLM evaluation
- Golden datasets, exact and fuzzy metrics, LLM-as-judge (biases, calibration against human
  labels), pairwise comparison, regression testing of prompts, statistical significance of
  differences.
### 7.9 [Optional] Advanced generation
- Self-consistency, ReAct prompting precursors, DSPy-style prompt optimisation.

---

## Phase 08 — Retrieval-augmented generation

**Goal:** grounded, cited, permission-aware answers over tenant documents, with measured
retrieval and answer quality.
**Prerequisites:** Phase 05, Phase 07, 1.7.
**Cognivex feature:** F8. The knowledge base and cited Q&A.

### 8.1 [Core] Document parsing
- PDF/HTML/DOCX extraction, layout and tables, OCR fallback (links to Phase 09), metadata.
### 8.2 [Core] Chunking
- Fixed, recursive, semantic and structure-aware chunking; overlap; parent–child chunks;
  measuring the effect of chunking on recall.
### 8.3 [Core] Embeddings for retrieval
- Bi-encoders, contrastive training, normalisation, dimensionality, domain adaptation, embedding
  model selection (MTEB caveats).
### 8.4 [Core] Vector search
- Scratch: exact search and a simple IVF index, compared with HNSW (graph search intuition);
  recall vs latency; pgvector (HNSW/IVFFlat); Qdrant only if it is justified.
### 8.5 [Core] Lexical search: BM25
- Scratch: BM25 derivation and implementation; Postgres full-text search.
### 8.6 [Core] Hybrid retrieval and reranking
- Reciprocal rank fusion, score normalisation, cross-encoder rerankers, latency budgets.
### 8.7 [Core] Generation with citations
- Grounding prompts, citation formats, answer attribution checking, abstaining ("I don't know").
### 8.8 [Core] Permission-aware retrieval
- Document ACLs, pre-filtering vs post-filtering, tenant isolation with Postgres row-level
  security, leakage tests.
### 8.9 [Core] RAG evaluation
- Retrieval metrics (recall@k, MRR, nDCG), answer metrics (faithfulness, relevance, correctness),
  synthetic question generation and its biases, scratch implementations of evaluator metrics.
### 8.10 [Core] Advanced, graph and agentic RAG
- Query rewriting, HyDE, multi-query, knowledge graphs from documents (entity–relation
  extraction), graph traversal retrieval, agentic retrieval loops (bridge to Phase 11).

---

## Phase 09 — Computer vision and multimodal AI

**Goal:** extract structured information from images, scans and video; connect vision with
language.
**Prerequisites:** 4.8, 4.12, Phase 06.
**Cognivex feature:** F9. Document and image intelligence: invoice OCR and field extraction,
product image classification and search, defect detection and a VLM "ask about this image"
feature.

### 9.1 [Core] Image fundamentals and OpenCV
- Pixels, colour spaces, filtering and convolution, edges, thresholding, morphology,
  geometric transforms, deskewing scanned documents.
### 9.2 [Core] Image classification (production)
- Data augmentation, pretrained backbones (ResNet/EfficientNet), evaluation, confusion analysis.
### 9.3 [Core] Object detection
- IoU, anchors vs anchor-free, NMS (scratch), mAP evaluation, YOLO fine-tuning on a small dataset.
### 9.4 [Core] Segmentation
- Semantic vs instance segmentation, U-Net, Dice/IoU losses, SAM (prompted segmentation).
### 9.5 [Core] OCR and document AI
- The text detection → recognition pipeline, CTC loss (intuition), Tesseract vs deep OCR,
  layout-aware extraction, field validation.
### 9.6 [Core] Vision transformers
- Patch embeddings, ViT architecture; scratch: a small ViT on a toy dataset.
### 9.7 [Core] CLIP and contrastive multimodal learning
- InfoNCE loss, zero-shot classification, image–text search in pgvector.
### 9.8 [Core] Vision-language models
- Architecture (vision encoder + projector + LLM), small local VLMs, evaluation and
  hallucination in VLMs.
### 9.9 [Core] Diffusion models
- The forward noising process, the denoising objective, sampling, guidance; a tiny DDPM on a toy
  dataset; responsible-use considerations.
### 9.10 [Core] Video processing
- Frame sampling, optical flow basics, temporal models, keyframe extraction for indexing.

---

## Phase 10 — Audio and speech

**Goal:** process audio from raw signals to transcripts, speakers and synthesised speech.
**Prerequisites:** 1.8, Phase 04, 6.2.
**Cognivex feature:** F10. Meeting intelligence: upload or stream a meeting and get a
diarised transcript, summary, action items (via Phase 07) and optional TTS read-out.

### 10.1 [Core] Digital signal processing
- Sampling, Nyquist, aliasing, quantisation, filters, convolution in the time and frequency
  domains.
### 10.2 [Core] Fourier analysis
- DFT derivation, FFT complexity, windowing, leakage; scratch: a DFT checked against `np.fft`.
### 10.3 [Core] Spectrograms and audio features
- STFT, mel scale, log-mel spectrograms, MFCCs; scratch: a mel filterbank.
### 10.4 [Core] Voice activity detection
- Energy-based scratch VAD vs neural VAD (Silero); precision/recall trade-offs.
### 10.5 [Core] Automatic speech recognition
- CTC and attention-based ASR, Whisper architecture, WER (scratch), language and accent effects,
  faster-whisper/whisper.cpp on Apple Silicon.
### 10.6 [Core] Speaker diarisation
- Speaker embeddings, clustering, DER metric, overlapping speech.
### 10.7 [Core] Text-to-speech
- The text → phonemes → acoustic model → vocoder pipeline, local TTS (e.g. Piper), consent and
  voice-cloning risks.
### 10.8 [Core] Multilingual and streaming audio
- Chunked streaming ASR, latency vs accuracy, WebSockets, multilingual evaluation.

---

## Phase 11 — Agentic AI

**Goal:** build agents that are useful, bounded, observable and safe.
**Prerequisites:** Phase 07, Phase 08.
**Cognivex feature:** F11. Workflow agents (for example "investigate this anomaly", "draft a
customer response with evidence"), with tools, memory, approvals, checkpoints and an MCP server
exposing Cognivex capabilities.

### 11.1 [Core] The agent loop from scratch
- Observe → think → act loop, tool registry, stopping conditions, step budgets; scratch
  implementation with no framework.
### 11.2 [Core] Planning
- ReAct, plan-and-execute, reflection/self-critique, task decomposition, failure analysis.
### 11.3 [Core] State, memory and checkpoints
- Short-term vs long-term memory, episodic/semantic memory stores, state machines and graphs,
  durable checkpoints and resumption.
### 11.4 [Core] Orchestration with LangGraph
- Graph-based workflows, conditional edges, persistence; when a framework is worth it compared
  with your scratch loop.
### 11.5 [Core] Human-in-the-loop approval
- Approval gates for side-effecting tools, interrupt/resume, audit trails.
### 11.6 [Core] Reliability: retries, timeouts, idempotency
- Idempotency keys for tool calls, compensating actions, dead-letter handling.
### 11.7 [Core] Model Context Protocol
- MCP architecture (hosts, clients, servers, tools/resources/prompts), building a Cognivex MCP
  server, auth and scoping.
### 11.8 [Core] Multi-agent systems
- Supervisor/worker, handoffs, shared state, cost and failure amplification; when a single agent
  is better.
### 11.9 [Core] Agent evaluation
- Task success rate, trajectory evaluation, tool-call accuracy, cost/latency per task,
  simulated users, regression suites.
### 11.10 [Core] Safe tool execution (T-SEC)
- Least-privilege tools, sandboxing code execution, indirect prompt injection via tool outputs,
  confused-deputy attacks.

---

## Phase 12 — Reinforcement learning

**Goal:** understand sequential decision-making and the RL foundations behind RLHF.
**Prerequisites:** 1.10, 1.13, Phase 04.
**Cognivex feature:** F12. A contextual bandit that learns which LLM route to use by cost and
quality, plus an RL lab with simulated environments.

### 12.1 [Core] MDPs and rewards
- States, actions, transitions, rewards, returns, discounting, policies, value functions, Bellman
  equations (derivation), reward design and reward hacking.
### 12.2 [Core] Multi-armed and contextual bandits
- Exploration vs exploitation, ε-greedy, UCB, Thompson sampling, regret; LinUCB; offline
  evaluation (inverse propensity scoring). Cognivex: the LLM route selector.
### 12.3 [Core] Dynamic programming
- Policy evaluation, policy iteration, value iteration on a gridworld (scratch).
### 12.4 [Core] Q-learning and SARSA
- Temporal-difference learning, on- vs off-policy; tabular Q-learning (scratch).
### 12.5 [Core] Deep Q-Networks
- Function approximation, replay buffers, target networks, double DQN; CartPole with Gymnasium.
### 12.6 [Core] Policy gradients
- REINFORCE derivation (log-derivative trick), baselines and variance reduction, actor-critic.
### 12.7 [Core] PPO
- Clipped surrogate objective, GAE, connection to RLHF (Phase 6.13).
### 12.8 [Optional] Advanced RL
- Offline RL, model-based RL, multi-agent RL.

---

## Phase 13 — MLOps and LLMOps

**Goal:** make models reproducible, deployable, observable and continuously improvable.
**Prerequisites:** Phase 03 onwards. Basics are threaded from Phase 01.
**Cognivex feature:** F13. Model registry, serving, monitoring and retraining for all Cognivex
models.

### 13.1 [Core] Experiment tracking (MLflow)
### 13.2 [Core] Dataset and model versioning (DVC, registry, lineage)
### 13.3 [Core] Reproducibility (seeds, lockfiles, containers, deterministic pipelines)
### 13.4 [Core] Model serving patterns (online/batch/streaming, FastAPI, model servers)
### 13.5 [Core] ONNX and inference optimisation (export, ONNX Runtime, batching, quantisation, benchmarks)
### 13.6 [Core] Monitoring and drift (data/concept drift, PSI/KS from scratch, performance monitoring)
### 13.7 [Core] Retraining and continuous training (triggers, champion/challenger, shadow and canary)
### 13.8 [Core] LLMOps (prompt versioning, online evals, tracing with OpenTelemetry/Langfuse, cost dashboards)
### 13.9 [Core] CI/CD for ML (GitHub Actions, model tests, eval gates, container builds)
### 13.10 [Core] Load testing and performance (Locust/k6, latency percentiles, capacity planning)
### 13.11 [Core] Observability (structured logs, metrics, traces, SLOs, alerting)

Each submodule includes a scratch component where educational (for example, a drift statistic or
a minimal model registry table) before the tool is adopted.

---

## Phase 14 — AI security and responsible AI

**Goal:** threat-model, attack and defend AI systems; measure fairness and privacy risks.
**Prerequisites:** threaded throughout; the dedicated phase comes after Phase 11.
**Cognivex feature:** F14. Guardrails, a red-team regression suite, privacy and fairness reports,
and a hardened multi-tenant platform.

### 14.1 [Core] Threat modelling for AI systems (STRIDE, OWASP Top 10 for LLM apps, MITRE ATLAS)
### 14.2 [Core] Prompt injection (direct/indirect), jailbreaks and defences (isolation, filtering, least privilege)
### 14.3 [Core] Adversarial examples (FGSM/PGD from scratch, robustness evaluation)
### 14.4 [Core] Data and model poisoning, supply-chain risk (pickle, model provenance, dependency pinning)
### 14.5 [Core] Privacy (PII detection/redaction, membership inference, differential privacy intuition, data minimisation)
### 14.6 [Core] Bias and fairness (metrics: demographic parity, equalised odds; mitigation; reporting)
### 14.7 [Core] Hallucination detection and mitigation (grounding checks, abstention, uncertainty)
### 14.8 [Core] Authentication, authorisation and tenant isolation (OAuth2/OIDC, JWT, RBAC/ABAC, Postgres RLS)
### 14.9 [Core] Audit logging and compliance (tamper-evident logs, retention, GDPR concepts, model cards)
### 14.10 [Core] Safe tool execution and sandboxing (containers, resource limits, egress control)

---

## Phase 15 — AI system design and Azure

**Goal:** design, deploy and operate Cognivex in the cloud with explicit trade-offs.
**Prerequisites:** threaded; dedicated phase after Phase 13/14.
**Cognivex feature:** F15. A cost-capped Azure deployment, **only with explicit approval**.

### 15.1 [Core] API design (REST, versioning, pagination, idempotency, error contracts)
### 15.2 [Core] Queues and async processing (task queues, Azure Service Bus/Storage Queues concepts, back-pressure)
### 15.3 [Core] Storage (relational, object, vector, cache; consistency and cost)
### 15.4 [Core] Distributed systems fundamentals (CAP, consistency models, replication, partitioning, consensus intuition)
### 15.5 [Core] Reliability (timeouts, retries, circuit breakers, bulkheads, graceful degradation, DR)
### 15.6 [Core] Scaling (horizontal/vertical, autoscaling, GPU scheduling, caching layers)
### 15.7 [Core] Docker in depth (multi-stage builds, image size, security scanning, non-root)
### 15.8 [Core] Infrastructure as code (Bicep or Terraform; environments; state)
### 15.9 [Core] Azure deployment (Container Apps, PostgreSQL Flexible Server, Blob Storage, Key Vault, managed identity, Monitor/App Insights)
### 15.10 [Core] Cost and operational trade-offs (budgets, alerts, scale-to-zero, on-demand training compute)
### 15.11 [Core] System design interviews (practice designing RAG at scale, a feature store, an LLM gateway, a real-time anomaly system)
### 15.12 [Optional] Kubernetes (AKS) and service decomposition, when justified

---

## Phase 16 — Capstone and comprehensive examination

- Integrate all features into a coherent demo of a Helio tenant journey.
- A comprehensive written and oral exam across all phases.
- Independent implementation and debugging tasks, done unassisted and timed.
- Architecture defence: present Cognivex and answer adversarial design questions.
- Targeted revision of every weak area found, with reassessment.

---

## Coverage check (CLAUDE.md topic → submodule)

| Required topic | Covered in |
|---|---|
| Python, typing, testing, debugging, DS&A, complexity | 1.1–1.4 |
| NumPy, pandas, SQL | 1.5–1.7 |
| Linear algebra, calculus, probability, statistics | 1.8–1.11 |
| Numerical stability, gradient descent | 1.12–1.13 |
| Ingestion, EDA, cleaning, feature engineering, ETL, validation | 2.1–2.5, 2.3 |
| Batch/streaming, Spark, Kafka | 2.6–2.7 |
| Regression, classification, trees, ensembles, SVM, KNN, NB | 3.2–3.6 |
| Clustering, PCA, anomaly detection, forecasting, recommenders | 3.9–3.12 |
| Cross-validation, leakage, calibration, tuning, explainability | 3.1, 3.7, 3.8, 3.13 |
| Perceptrons, backprop, losses, optimisers, initialisation, regularisation | 4.1–4.6 |
| CNN, RNN, LSTM, GRU, autoencoders, GANs, transfer learning | 4.8–4.12 |
| Tokenisation, TF-IDF, embeddings, sentiment, NER, topics, seq2seq, BERT | 5.1–5.8 |
| BPE, attention, positional encoding, RoPE, masking, decoder-only | 6.1–6.4 |
| Pretraining, sampling, KV cache, fine-tuning, LoRA/QLoRA | 6.5–6.10 |
| Quantisation, distillation, preference optimisation | 6.11–6.13 |
| Prompting, context engineering, structured outputs, tool calling, streaming | 7.1–7.5 |
| Routing, fallbacks, caching, cost, evaluation | 7.6–7.8 |
| Parsing, chunking, embeddings, vector search, BM25, hybrid, reranking, citations | 8.1–8.7 |
| Advanced/graph/agentic RAG, permission-aware retrieval, RAG evaluation | 8.8–8.10 |
| OpenCV, classification, detection, segmentation, OCR, ViT, CLIP, VLMs, diffusion, video | 9.1–9.10 |
| Signal processing, Fourier, spectrograms, ASR, TTS, VAD, diarisation, multilingual/streaming | 10.1–10.8 |
| Agent loops, planning, state, memory, orchestration, multi-agent, MCP, approval, retries, checkpoints, evaluation | 11.1–11.10 |
| MDPs, rewards, bandits, Q-learning, DQN, policy gradients, PPO, simulated environments | 12.1–12.7 |
| Tracking, versioning, registries, reproducibility, serving, ONNX, optimisation, drift, retraining, eval, tracing, CI/CD, load testing, observability | 13.1–13.11 |
| Prompt injection, adversarial examples, poisoning, privacy, bias, hallucinations, access control, tenant isolation, audit logs, safe tools | 14.1–14.10 |
| APIs, queues, storage, distributed systems, reliability, scaling, Docker, IaC, cloud, cost | 15.1–15.10 |

**Added beyond the required list (justified):** information theory (1.10; the basis of every
loss in later phases), experimentation and A/B testing (1.11; needed to evaluate features
honestly), Git and environment fundamentals (0.2–0.3), data governance and PII (2.8), SQL
internals and query plans (1.7), time-series backtesting (3.11), ranking metrics (3.12),
calibration (3.7), VAE (4.10), LLM-as-judge validity (7.8), contextual bandits for model routing
(12.2), threat modelling frameworks (14.1).
