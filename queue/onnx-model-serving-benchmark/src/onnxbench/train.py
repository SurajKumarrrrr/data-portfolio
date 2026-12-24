"""Model pipelines: preprocessing + classifier, trained on the synthetic loan data."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from onnxbench.data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET

MODEL_NAMES = ("logreg", "random_forest", "gradient_boosting")


def _preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """One-hot encode categoricals; scale numerics only for models that need it.

    Tree models get raw numerics on purpose: sklearn trees already compare in float32,
    so passing values through unchanged keeps ONNX split decisions bit-identical.
    """
    numeric = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_pipeline(name: str, seed: int = 42) -> Pipeline:
    """Return an unfitted pipeline for one of :data:`MODEL_NAMES`."""
    if name == "logreg":
        return Pipeline(
            [("prep", _preprocessor(True)), ("clf", LogisticRegression(max_iter=1000, C=1.0))]
        )
    if name == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=5, n_jobs=1, random_state=seed
        )
        return Pipeline([("prep", _preprocessor(False)), ("clf", clf)])
    if name == "gradient_boosting":
        clf = GradientBoostingClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.1, random_state=seed
        )
        return Pipeline([("prep", _preprocessor(False)), ("clf", clf)])
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")


@dataclass
class TrainedModel:
    name: str
    pipeline: Pipeline
    test_auc: float


def split(df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 80/20 train/test split."""
    train, test = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=seed)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def train_model(name: str, train: pd.DataFrame, test: pd.DataFrame, seed: int = 42) -> TrainedModel:
    """Fit a pipeline and report its ROC-AUC on the hold-out set."""
    pipe = build_pipeline(name, seed)
    pipe.fit(train[FEATURES], train[TARGET])
    auc = roc_auc_score(test[TARGET], pipe.predict_proba(test[FEATURES])[:, 1])
    return TrainedModel(name=name, pipeline=pipe, test_auc=float(auc))
