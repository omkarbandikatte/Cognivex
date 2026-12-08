# Interview Question Bank

Questions are grouped by topic and level (F = fundamentals, M = maths/derivation, I = internals,
P = practical/coding, D = debugging, S = system design/security). Model answers are **not**
stored here, so that the bank stays usable for assessment. The bank grows every module.

## Python and engineering
- [F] What is the difference between a list and a tuple beyond mutability? When does it matter?
- [I] Why are mutable default arguments dangerous? Predict the output of a given snippet.
- [I] What does the GIL prevent, and when do threads still help in Python?
- [P] Implement an LRU cache with O(1) operations.
- [D] A pytest fixture leaks state between tests: how do you find and fix it?

## Data and SQL
- [F] INNER vs LEFT JOIN: what happens to unmatched rows and to NULLs in aggregates?
- [P] Write a query for each customer's second-highest order value.
- [I] When does a B-tree index not help a query?
- [S] How would you make an ingestion job idempotent?

## Mathematics
- [M] Derive the gradient of the MSE for linear regression in matrix form.
- [M] Show that minimising cross-entropy equals maximising likelihood for a classifier.
- [M] Why does the softmax need a max-subtraction trick? Prove it doesn't change the output.
- [F] What does a p-value mean? Give two common misinterpretations.

## Classical ML
- [F] Bias–variance trade-off: how do bagging and boosting each act on it?
- [I] Why does L1 regularisation produce sparse weights?
- [D] Your validation AUC is 0.99 on a churn model. What do you check first?
- [P] Implement k-means with k-means++ initialisation.

## Deep learning
- [M] Derive backprop for softmax + cross-entropy.
- [I] Why does He initialisation scale variance by 2/fan_in?
- [D] Training loss is NaN after 200 steps. List causes in order of likelihood.

## Transformers and LLMs
- [M] Why divide attention scores by √dₖ?
- [I] How does a KV cache change the time complexity of generation?
- [I] Explain LoRA's parameter savings for a d×d weight with rank r.
- [F] Temperature vs top-p: what does each change about the distribution?

## GenAI, RAG and agents
- [S] Design a permission-aware RAG system for 10k tenants.
- [I] Why combine BM25 with dense retrieval? When does each fail?
- [S] How do you prevent indirect prompt injection from causing tool misuse?
- [P] Implement reciprocal rank fusion.

## MLOps and system design
- [F] What is the difference between data drift and concept drift?
- [S] Design an LLM gateway with fallbacks, budgets and caching.
- [I] What exactly makes a training run reproducible?

## Security and responsible AI
- [S] Threat-model an agent that can send emails on a user's behalf.
- [F] What is membership inference, and why does overfitting make it easier?
