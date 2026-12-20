"""Stage 4 - score the model on the hold-out set against a naive baseline.

Writes
- reports/metrics.json            (DVC metric: compared by ``dvc metrics diff`` / ``dvc exp show``)
- reports/plots/predictions.csv   (DVC plot: actual vs predicted)
- reports/plots/importance.csv    (DVC plot: permutation importance per feature)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from dvcml.features import FEATURES, TARGET
from dvcml.io import ensure_parent, write_json
from dvcml.params import load_params


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE, RMSE, MAPE (in %) and R² - computed by hand so the definitions are explicit."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mape_pct": float(np.mean(np.abs(err) / np.abs(y_true)) * 100),
        "r2": 1.0 - ss_res / ss_tot if ss_tot else 0.0,
    }


def _age_bucket(age: pd.Series) -> pd.Series:
    return pd.cut(age, bins=[-1, 2, 5, 8, 12, 100], labels=["0-2", "3-5", "6-8", "9-12", "13+"])


def baseline_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """What a dealer's rule of thumb would do: median price per brand and age bucket."""
    keyed = train.assign(bucket=_age_bucket(train["age_years"]))
    medians = keyed.groupby(["brand", "bucket"], observed=True)[TARGET].median()
    fallback = train[TARGET].median()
    test_keys = pd.MultiIndex.from_arrays([test["brand"], _age_bucket(test["age_years"])])
    return medians.reindex(test_keys).fillna(fallback).to_numpy()


def segment_mae(test: pd.DataFrame, y_pred: np.ndarray, column: str) -> dict[str, float]:
    abs_err = (pd.Series(y_pred, index=test.index) - test[TARGET]).abs()
    return {str(k): float(v) for k, v in abs_err.groupby(test[column]).mean().sort_index().items()}


def evaluate(model, train: pd.DataFrame, test: pd.DataFrame, segment_column: str, seed: int):
    """Return (metrics dict, predictions frame, importance frame)."""
    y_pred = model.predict(test[FEATURES])
    base_pred = baseline_predict(train, test)
    model_m = regression_metrics(test[TARGET], y_pred)
    base_m = regression_metrics(test[TARGET], base_pred)
    metrics = {
        "model": model_m,
        "baseline": base_m,
        "mae_improvement_vs_baseline_pct": 100 * (1 - model_m["mae"] / base_m["mae"]),
        f"mae_by_{segment_column}": segment_mae(test, y_pred, segment_column),
        "test_rows": len(test),
    }

    predictions = pd.DataFrame(
        {"listing_id": test["listing_id"], "actual": test[TARGET], "predicted": y_pred.round(0)}
    )

    sample = test.sample(n=min(2_000, len(test)), random_state=seed)
    imp = permutation_importance(
        model, sample[FEATURES], sample[TARGET], n_repeats=5, random_state=seed,
        scoring="neg_mean_absolute_error",
    )
    importance = (
        pd.DataFrame({"feature": FEATURES, "mae_increase_eur": imp.importances_mean})
        .sort_values("mae_increase_eur", ascending=False)
        .reset_index(drop=True)
    )
    return metrics, predictions, importance


def _round(obj):
    if isinstance(obj, dict):
        return {k: _round(v) for k, v in obj.items()}
    return round(obj, 4) if isinstance(obj, float) else obj


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--model", default="models/model.joblib")
    parser.add_argument("--train", default="data/prepared/train.parquet")
    parser.add_argument("--test", default="data/prepared/test.parquet")
    parser.add_argument("--metrics", default="reports/metrics.json")
    parser.add_argument("--plots-dir", default="reports/plots")
    args = parser.parse_args()

    params = load_params(args.params)
    model = joblib.load(args.model)
    metrics, preds, importance = evaluate(
        model,
        pd.read_parquet(args.train),
        pd.read_parquet(args.test),
        params.evaluate.segment_column,
        params.seed,
    )
    metrics["model_name"] = params.train.model
    write_json(_round(metrics), args.metrics)
    plots = Path(args.plots_dir)
    preds.to_csv(ensure_parent(plots / "predictions.csv"), index=False)
    importance.round(2).to_csv(plots / "importance.csv", index=False)
    m = metrics["model"]
    print(
        f"evaluate: {params.train.model} MAE={m['mae']:.0f} EUR RMSE={m['rmse']:.0f} "
        f"R2={m['r2']:.3f} (baseline MAE={metrics['baseline']['mae']:.0f})"
    )


if __name__ == "__main__":
    main()
