"""Classical machine learning from scratch. Each model is tested against scikit-learn."""

from cognivex_ml.classical.forecasting import (
    HoltWinters,
    naive_forecast,
    seasonal_naive_forecast,
)
from cognivex_ml.classical.linear import LinearRegression, LinearSVM, LogisticRegression
from cognivex_ml.classical.neighbors import GaussianNB, KNNClassifier
from cognivex_ml.classical.recommenders import ItemItemCF
from cognivex_ml.classical.trees import DecisionTree, GradientBoosting, RandomForest
from cognivex_ml.classical.unsupervised import PCA, IsolationForest, KMeans

__all__ = [
    "PCA",
    "DecisionTree",
    "GaussianNB",
    "GradientBoosting",
    "HoltWinters",
    "IsolationForest",
    "ItemItemCF",
    "KMeans",
    "KNNClassifier",
    "LinearRegression",
    "LinearSVM",
    "LogisticRegression",
    "RandomForest",
    "naive_forecast",
    "seasonal_naive_forecast",
]
