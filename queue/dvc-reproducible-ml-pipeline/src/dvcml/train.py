"""Stage 3 - fit a preprocessing + model sklearn Pipeline and persist it with joblib."""

from __future__ import annotations

import argparse
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from dvcml.features import CATEGORICAL, FEATURES, NUMERIC, TARGET
from dvcml.io import ensure_parent
from dvcml.params import TrainParams, load_params


def _preprocessor(model_name: str) -> ColumnTransformer:
    """Linear models need one-hot + scaling; tree models are fine with ordinal codes."""
    if model_name == "ridge":
        cat = OneHotEncoder(handle_unknown="ignore", min_frequency=10)
        num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    else:
        cat = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        num = SimpleImputer(strategy="median")
    return ColumnTransformer([("cat", cat, CATEGORICAL), ("num", num, NUMERIC)])


def _estimator(model_name: str, kwargs: dict[str, Any], seed: int):
    if model_name == "ridge":
        return Ridge(**kwargs)
    if model_name == "random_forest":
        return RandomForestRegressor(random_state=seed, n_jobs=-1, **kwargs)
    if model_name == "hist_gb":
        # first len(CATEGORICAL) columns out of the ColumnTransformer are the ordinal codes
        cat_mask = [True] * len(CATEGORICAL) + [False] * len(NUMERIC)
        return HistGradientBoostingRegressor(
            random_state=seed, categorical_features=cat_mask, **kwargs
        )
    raise ValueError(f"unknown model {model_name!r}")


def build_model(params: TrainParams, seed: int):
    """Return an unfitted estimator. With ``log_target`` the model learns log(price)."""
    pipe = Pipeline(
        [
            ("preprocess", _preprocessor(params.model)),
            ("model", _estimator(params.model, params.model_kwargs(), seed)),
        ]
    )
    if params.log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe


def train(df: pd.DataFrame, params: TrainParams, seed: int):
    model = build_model(params, seed)
    model.fit(df[FEATURES], df[TARGET])
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--train", default="data/prepared/train.parquet")
    parser.add_argument("--model", default="models/model.joblib")
    args = parser.parse_args()

    params = load_params(args.params)
    df = pd.read_parquet(args.train)
    model = train(df, params.train, params.seed)
    joblib.dump(model, ensure_parent(args.model))
    print(f"train: fitted {params.train.model} on {len(df):,} rows -> {args.model}")


if __name__ == "__main__":
    main()
