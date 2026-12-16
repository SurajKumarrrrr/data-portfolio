"""The monitored model: a plain, well-understood scikit-learn credit-default scorer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from driftwatch.data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET


@dataclass
class TrainedModel:
    pipeline: Pipeline
    holdout_auc: float
    holdout_brier: float
    holdout_scores: np.ndarray  # scores on the holdout = reference distribution for prediction drift

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(df[FEATURES])[:, 1]


def build_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC_FEATURES),
            # unseen production categories (e.g. a new channel) are encoded as all-zeros, not an error
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])


def train_model(reference: pd.DataFrame, seed: int = 42) -> TrainedModel:
    """Fit on 70 % of the reference window, keep 30 % as holdout for baseline metrics."""
    train, hold = train_test_split(reference, test_size=0.3, random_state=seed, stratify=reference[TARGET])
    pipe = build_pipeline().fit(train[FEATURES], train[TARGET])
    scores = pipe.predict_proba(hold[FEATURES])[:, 1]
    return TrainedModel(
        pipeline=pipe,
        holdout_auc=float(roc_auc_score(hold[TARGET], scores)),
        holdout_brier=float(brier_score_loss(hold[TARGET], scores)),
        holdout_scores=scores,
    )
