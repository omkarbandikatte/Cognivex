"""Every scratch model is compared with scikit-learn on the same data."""

import functools

import numpy as np
import pytest
from sklearn import datasets, decomposition, linear_model, metrics, naive_bayes, neighbors, tree
from sklearn.cluster import KMeans as SKKMeans
from sklearn.preprocessing import StandardScaler

from cognivex_ml.classical import (
    PCA,
    DecisionTree,
    GaussianNB,
    GradientBoosting,
    HoltWinters,
    IsolationForest,
    ItemItemCF,
    KMeans,
    KNNClassifier,
    LinearRegression,
    LinearSVM,
    LogisticRegression,
    RandomForest,
    naive_forecast,
    seasonal_naive_forecast,
)
from cognivex_ml.classical import metrics as M
from cognivex_ml.classical.model_selection import (
    PlattCalibrator,
    cross_val_score,
    expected_calibration_error,
    grid_search,
    kfold_indices,
    permutation_importance,
    reliability_curve,
    time_series_splits,
    train_test_split,
)


@pytest.fixture(scope="module")
def clf_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, y = datasets.make_classification(
        n_samples=600, n_features=6, n_informative=4, n_redundant=0, random_state=0
    )
    X = StandardScaler().fit_transform(X)
    return train_test_split(X, y, test_size=0.3, seed=0, stratify=True)


@pytest.fixture(scope="module")
def reg_data() -> tuple[np.ndarray, np.ndarray]:
    X, y = datasets.make_regression(n_samples=300, n_features=5, noise=10.0, random_state=0)
    return X, y


# ---------------------------------------------------------------- metrics
def test_metrics_match_sklearn() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.clip(y * 0.3 + rng.random(200) * 0.7, 0, 1)
    s[:20] = 0.5  # ties
    p = (s > 0.5).astype(int)
    assert M.roc_auc(y, s) == pytest.approx(metrics.roc_auc_score(y, s))
    assert M.log_loss(y, s) == pytest.approx(metrics.log_loss(y, s))
    pr, rc, f1 = M.precision_recall_f1(y, p)
    assert (pr, rc, f1) == pytest.approx(
        (metrics.precision_score(y, p), metrics.recall_score(y, p), metrics.f1_score(y, p))
    )
    np.testing.assert_array_equal(M.confusion_matrix(y, p), metrics.confusion_matrix(y, p))
    yr, pr_ = rng.normal(size=50), rng.normal(size=50)
    assert M.r2_score(yr, pr_) == pytest.approx(metrics.r2_score(yr, pr_))
    assert M.rmse(yr, pr_) == pytest.approx(np.sqrt(metrics.mean_squared_error(yr, pr_)))
    with pytest.raises(ValueError):
        M.mape([0, 1], [1, 1])


def test_accuracy_paradox() -> None:
    y = np.array([0] * 95 + [1] * 5)
    always_no = np.zeros(100)
    assert M.accuracy(y, always_no) == 0.95
    assert M.precision_recall_f1(y, always_no)[1] == 0.0  # recall: catches nothing


# ---------------------------------------------------------------- linear
def test_linear_and_ridge_match_sklearn(reg_data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = reg_data
    ours = LinearRegression().fit(X, y)
    ref = linear_model.LinearRegression().fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_, rtol=1e-8)
    ridge = LinearRegression(alpha=10.0).fit(X, y)
    np.testing.assert_allclose(ridge.coef_, linear_model.Ridge(alpha=10.0).fit(X, y).coef_)
    gd = LinearRegression(method="gd", lr=0.05, epochs=3000).fit(X, y)
    np.testing.assert_allclose(gd.coef_, ref.coef_, rtol=1e-3)


def test_logistic_matches_sklearn(clf_data: tuple[np.ndarray, ...]) -> None:
    Xtr, Xte, ytr, yte = clf_data
    ours = LogisticRegression(lr=0.5, epochs=5000).fit(Xtr, ytr)
    ref = linear_model.LogisticRegression(alpha=1e-6, max_iter=5000).fit(Xtr, ytr)  # ~unregularised
    np.testing.assert_allclose(ours.coef_, ref.coef_[0], rtol=0.05, atol=0.02)
    ours_auc = M.roc_auc(yte, ours.predict_proba(Xte))
    assert ours_auc == pytest.approx(M.roc_auc(yte, ref.predict_proba(Xte)[:, 1]), abs=0.01)


def test_linear_svm_separates(clf_data: tuple[np.ndarray, ...]) -> None:
    Xtr, Xte, ytr, yte = clf_data
    svm = LinearSVM(lam=0.01, lr=0.1, epochs=2000).fit(Xtr, ytr)
    ref = linear_model.LogisticRegression().fit(Xtr, ytr)
    assert M.accuracy(yte, svm.predict(Xte)) >= M.accuracy(yte, ref.predict(Xte)) - 0.05


# ---------------------------------------------------------------- trees
def test_decision_tree_matches_sklearn_split(clf_data: tuple[np.ndarray, ...]) -> None:
    Xtr, Xte, ytr, _ = clf_data
    ours = DecisionTree(max_depth=3).fit(Xtr, ytr)
    ref = tree.DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xtr, ytr)
    assert ours.root_ is not None
    assert ours.root_.feature == ref.tree_.feature[0]
    assert ours.root_.threshold == pytest.approx(ref.tree_.threshold[0])
    agree = np.mean(ours.predict(Xte) == ref.predict(Xte))
    assert agree > 0.95
    assert ours.feature_importances_.sum() == pytest.approx(1.0)


def test_regression_tree(reg_data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = reg_data
    ours = DecisionTree("regression", max_depth=4).fit(X, y)
    ref = tree.DecisionTreeRegressor(max_depth=4, random_state=0).fit(X, y)
    np.testing.assert_allclose(ours.predict(X), ref.predict(X))


def test_forest_and_boosting_beat_single_tree(clf_data: tuple[np.ndarray, ...]) -> None:
    Xtr, Xte, ytr, yte = clf_data
    single = M.roc_auc(
        yte, DecisionTree(max_depth=8, seed=0).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    )
    forest = M.roc_auc(yte, RandomForest(n_trees=40, seed=0).fit(Xtr, ytr).predict_proba(Xte)[:, 1])
    gb = GradientBoosting("classification", n_estimators=60, max_depth=2).fit(Xtr, ytr)
    boost = M.roc_auc(yte, gb.predict_proba(Xte))
    assert forest > single and boost > single
    assert forest > 0.9 and boost > 0.9


def test_gradient_boosting_regression(reg_data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = reg_data
    gb = GradientBoosting("regression", n_estimators=150, learning_rate=0.1).fit(X, y)
    assert M.r2_score(y, gb.predict(X)) > 0.9


# ---------------------------------------------------------------- knn / nb
def test_knn_matches_sklearn(clf_data: tuple[np.ndarray, ...]) -> None:
    Xtr, Xte, ytr, _ = clf_data
    ref = neighbors.KNeighborsClassifier(5).fit(Xtr, ytr).predict(Xte)
    assert np.mean(KNNClassifier(5).fit(Xtr, ytr).predict(Xte) == ref) > 0.98


def test_gaussian_nb_matches_sklearn(clf_data: tuple[np.ndarray, ...]) -> None:
    Xtr, Xte, ytr, _ = clf_data
    ref = naive_bayes.GaussianNB().fit(Xtr, ytr).predict(Xte)
    np.testing.assert_array_equal(GaussianNB().fit(Xtr, ytr).predict(Xte), ref)


# ---------------------------------------------------------------- unsupervised
def test_kmeans_recovers_blobs() -> None:
    X, _ = datasets.make_blobs(n_samples=300, centers=3, cluster_std=0.6, random_state=1)
    ours = KMeans(3, seed=0).fit(X)
    ref = SKKMeans(3, n_init=5, random_state=0).fit(X)
    assert ours.inertia_ == pytest.approx(ref.inertia_, rel=1e-6)
    assert metrics.adjusted_rand_score(ref.labels_, ours.labels_) == pytest.approx(1.0)


def test_pca_matches_sklearn() -> None:
    X = datasets.load_iris().data
    ours = PCA(2).fit(X)
    ref = decomposition.PCA(2).fit(X)
    np.testing.assert_allclose(ours.explained_variance_ratio_, ref.explained_variance_ratio_)
    np.testing.assert_allclose(np.abs(ours.components_), np.abs(ref.components_), atol=1e-8)
    full = PCA(4).fit(X)
    np.testing.assert_allclose(full.inverse_transform(full.transform(X)), X)


def test_isolation_forest_scores_outliers_higher() -> None:
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (300, 2)), [[8, 8], [-7, 9]]])
    scores = IsolationForest(n_trees=100, seed=0).fit(X).score_samples(X)
    assert scores[-2:].min() > np.quantile(scores[:-2], 0.99)


# ---------------------------------------------------------------- model selection
def test_splits() -> None:
    folds = list(kfold_indices(10, 5))
    assert sorted(np.concatenate([te for _, te in folds]).tolist()) == list(range(10))
    for tr, te in time_series_splits(20, 3):
        assert tr.max() < te.min()  # never train on the future


def test_cv_and_grid_search(clf_data: tuple[np.ndarray, ...]) -> None:
    Xtr, _, ytr, _ = clf_data
    scores = cross_val_score(lambda: KNNClassifier(5), Xtr, ytr, M.accuracy, k=5)
    assert len(scores) == 5 and np.mean(scores) > 0.8
    params, best = grid_search(KNNClassifier, {"k": [1, 15]}, Xtr, ytr, M.accuracy)
    manual = {
        k: np.mean(cross_val_score(functools.partial(KNNClassifier, k), Xtr, ytr, M.accuracy, k=3))
        for k in (1, 15)
    }
    assert params["k"] == max(manual, key=lambda k: manual[k])
    assert best == pytest.approx(max(manual.values()))


def test_platt_calibration_reduces_ece() -> None:
    rng = np.random.default_rng(0)
    true_p = rng.random(4000)
    y = (rng.random(4000) < true_p).astype(float)
    overconfident = np.clip(0.5 + 2.5 * (true_p - 0.5), 0.01, 0.99)
    logit = np.log(overconfident / (1 - overconfident))
    cal = PlattCalibrator().fit(logit[:2000], y[:2000]).predict_proba(logit[2000:])
    before = expected_calibration_error(y[2000:], overconfident[2000:])
    after = expected_calibration_error(y[2000:], cal)
    assert after < before / 2
    mean_p, frac, counts = reliability_curve(y, true_p)
    assert counts.sum() == 4000 and np.allclose(mean_p, frac, atol=0.06)


def test_permutation_importance_finds_signal() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] > 0).astype(float)  # only feature 0 matters
    model = DecisionTree(max_depth=3).fit(X, y)
    imp = permutation_importance(model, X, y, M.accuracy)
    assert imp.argmax() == 0 and imp[1] < 0.02 and imp[2] < 0.02


# ---------------------------------------------------------------- forecasting / recsys
def test_holt_winters_beats_naive_on_seasonal_series() -> None:
    t = np.arange(72)
    rng = np.random.default_rng(0)
    y = 100 + 2 * t + 20 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 2, 72)
    train, test = y[:60], y[60:]
    hw = HoltWinters(season=12, alpha=0.4, beta=0.1, gamma=0.3).fit(train).forecast(12)
    assert M.mae(test, hw) < M.mae(test, seasonal_naive_forecast(train, 12, 12))
    assert M.mae(test, hw) < M.mae(test, naive_forecast(train, 12))


def test_item_item_cf() -> None:
    # Users who buy item 0 also buy item 1; item 2 is bought by a different group.
    R = np.array([[1, 1, 0], [1, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 1]])
    cf = ItemItemCF().fit(R)
    assert cf.similar_items(0, 1)[0][0] == 1
    assert cf.recommend(2, 1)[0][0] == 1  # user 2 has item 0, so recommend item 1
