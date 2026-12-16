"""Item-item collaborative filtering.

Build a user x item interaction matrix R. Two items are similar when the same users buy them:
sim(i, j) = cosine(R[:, i], R[:, j]). To recommend for a user, score each unseen item by the
similarity-weighted sum of the items the user already has. This scales well because item-item
similarities are stable and can be precomputed. The weakness is cold start: new items have no
interactions yet.
"""

import numpy as np
from numpy.typing import ArrayLike

from cognivex_ml.classical._types import FloatArray


class ItemItemCF:
    def fit(self, R: ArrayLike) -> "ItemItemCF":
        self.R_ = np.asarray(R, dtype=np.float64)
        norms = np.linalg.norm(self.R_, axis=0)
        norms[norms == 0] = 1.0
        normalised = self.R_ / norms
        self.sim_: FloatArray = normalised.T @ normalised
        np.fill_diagonal(self.sim_, 0.0)
        return self

    def similar_items(self, item: int, k: int = 5) -> list[tuple[int, float]]:
        order = np.argsort(-self.sim_[item])[:k]
        return [(int(j), float(self.sim_[item, j])) for j in order if self.sim_[item, j] > 0]

    def recommend(self, user: int, k: int = 5) -> list[tuple[int, float]]:
        owned = self.R_[user] > 0
        scores = self.sim_ @ (self.R_[user] > 0).astype(np.float64)
        scores[owned] = -np.inf
        order = np.argsort(-scores)[:k]
        return [
            (int(j), float(scores[j])) for j in order if np.isfinite(scores[j]) and scores[j] > 0
        ]
