"""Recommenders sharing an API: ``fit(user_items)`` then ``recommend(user, user_items, k)``."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import scipy.sparse as sp


class Recommender(ABC):
    name: str = "base"

    @abstractmethod
    def fit(self, user_items: sp.csr_matrix) -> Recommender:
        """Train on a user x item matrix (values are interaction strengths)."""

    @abstractmethod
    def score(self, user: int, user_items: sp.csr_matrix) -> np.ndarray:
        """Return a score for every item for ``user``."""

    def recommend(
        self, user: int, user_items: sp.csr_matrix, k: int = 10, exclude_seen: bool = True
    ) -> np.ndarray:
        """Top-k item ids, best first, optionally skipping items already in train."""
        scores = self.score(user, user_items).astype(np.float64, copy=True)
        if exclude_seen:
            seen = user_items.indices[user_items.indptr[user] : user_items.indptr[user + 1]]
            scores[seen] = -np.inf
        k = min(k, scores.size)
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return top[np.isfinite(scores[top])]


class PopularityRecommender(Recommender):
    """Non-personalised baseline: most-interacted items overall."""

    name = "popularity"

    def fit(self, user_items: sp.csr_matrix) -> PopularityRecommender:
        self.popularity_ = np.asarray((user_items > 0).sum(axis=0)).ravel().astype(np.float64)
        return self

    def score(self, user: int, user_items: sp.csr_matrix) -> np.ndarray:
        return self.popularity_


class ItemKNNRecommender(Recommender):
    """Item-based collaborative filtering with cosine similarity on binarised interactions."""

    name = "item_knn"

    def __init__(self, n_neighbors: int = 50) -> None:
        self.n_neighbors = n_neighbors

    def fit(self, user_items: sp.csr_matrix) -> ItemKNNRecommender:
        binary = (user_items > 0).astype(np.float64).tocsc()
        norms = np.sqrt(np.asarray(binary.multiply(binary).sum(axis=0)).ravel())
        norms[norms == 0] = 1.0
        normed = binary @ sp.diags(1.0 / norms)
        sim = (normed.T @ normed).toarray()
        np.fill_diagonal(sim, 0.0)
        # Keep only the strongest neighbours per item to cut noise.
        if self.n_neighbors < sim.shape[0]:
            drop = np.argpartition(-sim, self.n_neighbors, axis=1)[:, self.n_neighbors :]
            np.put_along_axis(sim, drop, 0.0, axis=1)
        self.similarity_ = sim
        return self

    def score(self, user: int, user_items: sp.csr_matrix) -> np.ndarray:
        row = (user_items[user] > 0).astype(np.float64)
        return np.asarray(row @ self.similarity_).ravel()


class ALSRecommender(Recommender):
    """Implicit ALS (Hu, Koren & Volinsky, 2008), implemented with NumPy.

    Expects a *confidence* matrix C (see ``preprocess.confidence``). Preference p_ui is 1
    where C has an entry and 0 elsewhere. Each half-step solves, per user u,
        (YᵀY + Yᵀ(Cᵤ − I)Y + λI) xᵤ = YᵀCᵤ pᵤ
    which only touches the items u interacted with, thanks to the YᵀY precomputation.
    """

    name = "als"

    def __init__(
        self, factors: int = 32, regularization: float = 0.1, iterations: int = 15, seed: int = 0
    ) -> None:
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.seed = seed
        self.loss_history_: list[float] = []

    @staticmethod
    def _solve(conf: sp.csr_matrix, fixed: np.ndarray, reg: float) -> np.ndarray:
        n, f = conf.shape[0], fixed.shape[1]
        gram = fixed.T @ fixed + reg * np.eye(f)
        out = np.zeros((n, f))
        for i in range(n):
            start, end = conf.indptr[i], conf.indptr[i + 1]
            if start == end:
                continue
            idx = conf.indices[start:end]
            c = conf.data[start:end]
            y = fixed[idx]
            a = gram + (y.T * (c - 1.0)) @ y
            b = y.T @ c
            out[i] = np.linalg.solve(a, b)
        return out

    def _loss(self, conf: sp.csr_matrix) -> float:
        """Full weighted squared loss + L2 (cheap via the YᵀY trick)."""
        x, y = self.user_factors_, self.item_factors_
        # sum over all (u,i) of p - x·y with weight 1 → ||XYᵀ||² expanded, then fix observed cells.
        total = float(np.sum((x.T @ x) * (y.T @ y)))
        coo = conf.tocoo()
        pred = np.einsum("ij,ij->i", x[coo.row], y[coo.col])
        total += float(np.sum(coo.data * (1.0 - pred) ** 2 - pred**2))
        total += self.regularization * float(np.sum(x**2) + np.sum(y**2))
        return total

    def fit(self, user_items: sp.csr_matrix) -> ALSRecommender:
        conf = user_items.tocsr().astype(np.float64)
        conf_t = conf.T.tocsr()
        rng = np.random.default_rng(self.seed)
        n_users, n_items = conf.shape
        self.user_factors_ = rng.normal(0, 0.01, size=(n_users, self.factors))
        self.item_factors_ = rng.normal(0, 0.01, size=(n_items, self.factors))
        self.loss_history_ = []
        for _ in range(self.iterations):
            self.user_factors_ = self._solve(conf, self.item_factors_, self.regularization)
            self.item_factors_ = self._solve(conf_t, self.user_factors_, self.regularization)
            self.loss_history_.append(self._loss(conf))
        return self

    def score(self, user: int, user_items: sp.csr_matrix) -> np.ndarray:
        return self.item_factors_ @ self.user_factors_[user]

    def similar_items(self, item: int, k: int = 10) -> np.ndarray:
        """Nearest items by cosine similarity of learned factors (excluding the item itself)."""
        y = self.item_factors_
        norms = np.linalg.norm(y, axis=1)
        norms[norms == 0] = 1.0
        sims = (y @ y[item]) / (norms * norms[item])
        sims[item] = -np.inf
        top = np.argpartition(-sims, k)[:k]
        return top[np.argsort(-sims[top])]
