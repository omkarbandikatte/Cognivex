# Phase 03: Classical machine learning

**What was built**

* `cognivex_ml.classical`: scratch implementations of linear/ridge regression, logistic
  regression, a linear SVM, CART decision trees, random forests, gradient boosting, KNN,
  Gaussian Naive Bayes, k-means++, PCA, isolation forest, metrics, CV/splits, grid search, Platt
  calibration, permutation importance, Holt-Winters and item-item collaborative filtering.
  Each one is tested against scikit-learn in `tests/test_classical.py`.
* Production insights in `apps/api/modules/insights/`: churn prediction (train/score), customer
  segmentation, daily-revenue anomaly detection, revenue forecasting with backtesting, and
  product recommendations.
* `core/model_store.py`: versioned model artefacts with SHA-256 integrity checks.
* The seed data now contains learnable behaviour: buying propensity per segment, 25% of
  customers churning, a "home" category per customer, and two incident days.

---

## 1. The ML workflow (memorise this)

1. Define the **target** and the **decision** it supports. Here: "no order in the next 90
   days", to drive retention calls.
2. Build point-in-time **features** (Phase 02).
3. **Split by time** for anything temporal.
4. Start with **baselines** (base rate, logistic regression, naive forecast).
5. Pick metrics that match the decision: PR-AUC for imbalance, and calibration if the
   probabilities themselves are used.
6. Explain and **monitor** (Phase 13).

## 2. Linear models (`classical/linear.py`)

* **OLS:** \(\min_w\lVert Xw-y\rVert^2\Rightarrow X^\top Xw=X^\top y\).
  **Ridge:** \((X^\top X+\lambda I)w=X^\top y\). Ridge is always invertible, shrinks
  weights and handles collinearity. **Lasso** (L1) drives weights exactly to 0, which acts as
  feature selection.
* **Logistic regression:** \(p=\sigma(w\cdot x+b)\). Log-loss gradient:
  \(\frac1n X^\top(p-y)\). `class_weight="balanced"` re-weights the rare class.
* **SVM:** hinge loss \(\max(0,1-y f(x))+\frac\lambda2\lVert w\rVert^2\) maximises the margin.
  Only the support vectors (points inside the margin) affect the solution. Kernels add
  non-linearity through \(K(x,x')\) without computing features explicitly.

## 3. Trees and ensembles (`classical/trees.py`)

* **CART** chooses the split that most reduces impurity: Gini \(1-\sum p_k^2\) for
  classification, variance for regression. The implementation scans sorted values with cumulative
  sums, so evaluating every threshold of a feature costs O(n log n) instead of O(n²). The test
  checks that its root split equals scikit-learn's.
* **Bias–variance:** deep trees have low bias and high variance. **Random forests** (bagging plus
  random feature subsets) cut variance by averaging decorrelated trees. **Gradient boosting** cuts
  bias by fitting each new shallow tree to the negative gradient (residuals for squared error,
  \(y-p\) for log loss), scaled by the learning rate.

## 4. Instance-based and probabilistic models (`classical/neighbors.py`)

* **KNN:** no training, O(nd) per query, needs scaled features, and suffers from the curse of
  dimensionality. All pairwise distances come from one matmul:
  \(\lVert q-x\rVert^2=\lVert q\rVert^2-2q\cdot x+\lVert x\rVert^2\).
* **Gaussian Naive Bayes:** \(\log P(c\mid x)=\log P(c)+\sum_j\log\mathcal N(x_j;\mu_{cj},\sigma^2_{cj})\).
  "Naive" means it assumes the features are conditionally independent.

## 5. Unsupervised learning (`classical/unsupervised.py`)

* **k-means:** alternate assign and update steps; inertia never increases; converges to a local
  optimum. k-means++ seeding samples \(\propto d^2\). The Helio segmentation uses log1p and
  standardised RFM, with silhouette ≈ 0.34.
* **PCA:** SVD of the centred data, \(X=USV^\top\). Components are the rows of \(V^\top\), and
  explained variance is \(S^2/(n-1)\). Signs are arbitrary, so the test compares absolute values.
* **Isolation forest:** anomalies are isolated in fewer random splits.
  Score: \(2^{-E[h(x)]/c(n)}\).

## 6. Evaluation, leakage and calibration (`classical/metrics.py`, `model_selection.py`)

* **Accuracy paradox:** with 95% negatives, "always no" scores 95% accuracy and 0 recall (tested).
* **ROC AUC** equals the probability that a positive outranks a negative (the Mann–Whitney
  identity used in the code). **PR-AUC** focuses on the positive class, so compare it with the
  base rate.
* **Time-series CV:** expanding window; never train on the future.
* **Calibration:** reliability curve and ECE. Platt scaling fits \(\sigma(a s+b)\) on held-out
  scores. In the test, it more than halves ECE for an over-confident model.
* **Permutation importance:** the drop in a held-out metric when one feature is shuffled. It's
  model-agnostic.

## 7. Production results (actually run on the seeded data)

**Churn** (`POST /v1/insights/churn/train`, `GET /v1/insights/churn/scores`): monthly snapshots,
a 90-day horizon, and a time split (70% earliest snapshots for training).

| Model | ROC AUC | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| Logistic regression (balanced) | 0.911 | 0.858 | 0.130 | 0.160 |
| **Hist gradient boosting (chosen)** | **0.927** | **0.873** | **0.118** | **0.132** |

The test base rate is 24.5%. Permutation importance is dominated by `recency_days` (0.17 AUC
drop), which matches how the data was generated. ECE ≈ 0.13 means the probabilities are only
moderately calibrated. Use them for ranking, or add calibration (Phase 13).

**Anomalies** (`/anomalies/daily-revenue`): both injected incident days are found
(2024-05-14, 2025-03-09), plus 4 other unusually large days. Flags require a robust z-score
(median/MAD) **and** an isolation-forest score in the top 1%.

**Forecasting** (`/forecast`): every forecaster the history supports is backtested on the last 6
months. For Helio, Holt's linear trend (MAE 35.3k) narrowly beats naive (35.3k) and clearly
beats seasonal naive (64.9k). For Orbit, plain naive wins. With only 24 months, full Holt-Winters
(which needs two seasons) isn't eligible. An earlier version wrongly used a 3-month season and
lost badly to the baseline, which is exactly why baselines are mandatory.

**Recommendations** (`/recommendations/{customer_id}`): item-item cosine CF over purchase sets.

## 8. Model storage and pickle safety

`joblib` files are pickles, and **loading a pickle can execute arbitrary code**. The store writes a
SHA-256 digest at save time and refuses to load a file whose digest differs
(`test_model_store_detects_tampering`). Model names are regex-validated to block path
traversal (`../escape`).

## 9. Interview questions

1. Derive the ridge solution. Why does it fix collinearity?
2. Why is the log-loss gradient \(X^\top(p-y)/n\)? Derive it from the sigmoid.
3. Bagging vs boosting: which reduces variance, which reduces bias, and why?
4. Your churn model has 0.95 accuracy. Why might it be useless? Which metrics do you report?
5. Why must churn data be split by time? What leaks with a random split?
6. What does an ECE of 0.13 tell you? How would you fix it?
7. Explain k-means++. Why does k-means converge, and why only to a local optimum?
8. Why is impurity-based importance biased? What does permutation importance measure instead?
9. Why is loading an untrusted pickle dangerous? How does Cognivex mitigate it?
10. Your forecaster loses to "same as last month". What do you do?
