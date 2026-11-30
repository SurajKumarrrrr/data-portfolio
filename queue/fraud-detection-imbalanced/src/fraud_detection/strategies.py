"""Model pipelines for the imbalance-handling strategies under comparison.

Every resampler lives *inside* an imblearn ``Pipeline`` so it is only ever applied to the
training folds during ``fit`` - never to validation or test data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .data import MERCHANT_CATEGORIES

STRATEGIES = ("baseline", "class_weight", "smote", "undersample")
MODELS = ("logreg", "hgb")

NUMERIC = ["log_amount", "amount_ratio", "log_distance", "txn_count_24h", "log_account_age"]
BINARY = ["is_foreign", "card_present", "new_device", "is_night"]
CATEGORICAL = ["merchant_category"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level feature engineering (stateless, so safe to apply before splitting)."""
    out = pd.DataFrame(index=df.index)
    out["log_amount"] = np.log1p(df["amount"])
    out["amount_ratio"] = np.log(df["amount"] / df["customer_avg_amount_30d"])
    out["log_distance"] = np.log1p(df["distance_from_home_km"])
    out["txn_count_24h"] = df["txn_count_24h"]
    out["log_account_age"] = np.log1p(df["account_age_days"])
    out["is_foreign"] = df["is_foreign"]
    out["card_present"] = df["card_present"]
    out["new_device"] = df["new_device"]
    out["is_night"] = (df["hour"] < 6).astype(int)
    out["merchant_category"] = df["merchant_category"]
    return out


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("bin", FunctionTransformer(), BINARY),
            (
                "cat",
                OneHotEncoder(categories=[MERCHANT_CATEGORIES], sparse_output=False),
                CATEGORICAL,
            ),
        ]
    )


def _estimator(model: str, balanced: bool, seed: int):
    weight = "balanced" if balanced else None
    if model == "logreg":
        return LogisticRegression(max_iter=2000, class_weight=weight, C=1.0)
    if model == "hgb":
        return HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_iter=300,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=1.0,
            class_weight=weight,
            random_state=seed,
        )
    raise ValueError(f"unknown model {model!r}, expected one of {MODELS}")


def build_pipeline(
    model: str, strategy: str, seed: int = 42, smote_ratio: float = 0.5
) -> Pipeline:
    """Return an unfitted pipeline for a (model, imbalance strategy) pair.

    ``smote_ratio`` is the minority/majority ratio after oversampling. Undersampling uses
    a 1:10 ratio so the model still sees a reasonable variety of legitimate behaviour.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}, expected one of {STRATEGIES}")
    steps: list[tuple[str, object]] = [("prep", _preprocessor())]
    if strategy == "smote":
        steps.append(("resample", SMOTE(sampling_strategy=smote_ratio, random_state=seed)))
    elif strategy == "undersample":
        steps.append(("resample", RandomUnderSampler(sampling_strategy=0.1, random_state=seed)))
    steps.append(("clf", _estimator(model, balanced=strategy == "class_weight", seed=seed)))
    return Pipeline(steps)
