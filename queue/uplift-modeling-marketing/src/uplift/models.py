"""Meta-learners for conditional average treatment effect (CATE) estimation.

All learners share one interface::

    model.fit(X, treatment, y)
    model.predict_uplift(X)  # -> estimated P(y=1 | x, T=1) - P(y=1 | x, T=0)

Base estimators are gradient-boosted trees from scikit-learn, which keeps the
dependency footprint small and the code easy to read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression


def default_classifier(seed: int = 0) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100, random_state=seed
    )


def default_regressor(seed: int = 0) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100, random_state=seed
    )


class UpliftModel(Protocol):
    name: str

    def fit(self, X: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> UpliftModel: ...

    def predict_uplift(self, X: np.ndarray) -> np.ndarray: ...


def _check(X: np.ndarray, treatment: np.ndarray, y: np.ndarray) -> None:
    if not (len(X) == len(treatment) == len(y)):
        raise ValueError("X, treatment and y must have the same length")
    if set(np.unique(treatment)) != {0, 1}:
        raise ValueError("treatment must contain both 0 and 1")


@dataclass
class SLearner:
    """Single model with the treatment flag as an extra feature."""

    base: object = field(default_factory=default_classifier)
    name: str = "S-learner"

    def fit(self, X, treatment, y):
        _check(X, treatment, y)
        self.model_ = clone(self.base).fit(np.column_stack([X, treatment]), y)
        return self

    def predict_uplift(self, X):
        ones, zeros = np.ones(len(X)), np.zeros(len(X))
        p1 = self.model_.predict_proba(np.column_stack([X, ones]))[:, 1]
        p0 = self.model_.predict_proba(np.column_stack([X, zeros]))[:, 1]
        return p1 - p0


@dataclass
class TLearner:
    """Two independent outcome models, one per arm."""

    base: object = field(default_factory=default_classifier)
    name: str = "T-learner"

    def fit(self, X, treatment, y):
        _check(X, treatment, y)
        t = treatment == 1
        self.model_t_ = clone(self.base).fit(X[t], y[t])
        self.model_c_ = clone(self.base).fit(X[~t], y[~t])
        return self

    def predict_outcomes(self, X) -> tuple[np.ndarray, np.ndarray]:
        """Return (p0, p1) - predicted conversion without / with treatment."""
        return self.model_c_.predict_proba(X)[:, 1], self.model_t_.predict_proba(X)[:, 1]

    def predict_uplift(self, X):
        p0, p1 = self.predict_outcomes(X)
        return p1 - p0


@dataclass
class XLearner:
    """X-learner (Kuenzel et al., 2019).

    1. Fit outcome models mu0, mu1 per arm (as in the T-learner).
    2. Impute individual effects: D1 = y - mu0(x) for treated, D0 = mu1(x) - y for control.
    3. Regress D1 on X (treated) and D0 on X (control) -> tau1, tau0.
    4. Blend with the propensity score g(x): tau = g * tau0 + (1 - g) * tau1.
    """

    base: object = field(default_factory=default_classifier)
    effect_base: object = field(default_factory=default_regressor)
    name: str = "X-learner"

    def fit(self, X, treatment, y):
        _check(X, treatment, y)
        t = treatment == 1
        self.outcomes_ = TLearner(self.base).fit(X, treatment, y)
        mu0_t = self.outcomes_.model_c_.predict_proba(X[t])[:, 1]
        mu1_c = self.outcomes_.model_t_.predict_proba(X[~t])[:, 1]
        self.tau1_ = clone(self.effect_base).fit(X[t], y[t] - mu0_t)
        self.tau0_ = clone(self.effect_base).fit(X[~t], mu1_c - y[~t])
        self.propensity_ = LogisticRegression(max_iter=1000).fit(X, treatment)
        return self

    def predict_uplift(self, X):
        g = self.propensity_.predict_proba(X)[:, 1]
        return g * self.tau0_.predict(X) + (1.0 - g) * self.tau1_.predict(X)


@dataclass
class ResponseModel:
    """Baseline: classic propensity-to-buy model that ignores the treatment.

    Its "uplift" score is just P(convert | x). Targeting by it is what most
    marketing teams do by default - and it mostly picks sure things.
    """

    base: object = field(default_factory=default_classifier)
    name: str = "Response model"

    def fit(self, X, treatment, y):
        _check(X, treatment, y)
        self.model_ = clone(self.base).fit(X, y)
        return self

    def predict_uplift(self, X):
        return self.model_.predict_proba(X)[:, 1]


@dataclass
class RandomScorer:
    """Random ranking - the lower bound every model must beat."""

    seed: int = 0
    name: str = "Random"

    def fit(self, X, treatment, y):
        _check(X, treatment, y)
        return self

    def predict_uplift(self, X):
        return np.random.default_rng(self.seed).random(len(X))
