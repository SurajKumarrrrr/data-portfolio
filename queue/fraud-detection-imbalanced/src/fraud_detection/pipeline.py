"""End-to-end experiment: generate data, train every (model, strategy) pair, evaluate."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import TARGET, GeneratorConfig, generate_transactions, time_split
from .evaluation import (
    DEFAULT_COST,
    CostModel,
    best_threshold_cost,
    best_threshold_f1,
    bootstrap_pr_auc_ci,
    confusion_at,
    expected_cost,
    precision_recall_f1,
    ranking_metrics,
)
from .strategies import MODELS, STRATEGIES, build_pipeline, engineer_features


@dataclass
class ExperimentResult:
    metrics: pd.DataFrame
    split_summary: pd.DataFrame
    test_scores: dict[str, np.ndarray] = field(default_factory=dict)
    y_test: np.ndarray | None = None
    test_amounts: np.ndarray | None = None
    no_model_cost: float = 0.0


def _split_summary(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, part in parts.items():
        rows.append(
            {
                "split": name,
                "rows": len(part),
                "frauds": int(part[TARGET].sum()),
                "fraud_rate_pct": round(100 * part[TARGET].mean(), 3),
                "from": part["timestamp"].min().date().isoformat(),
                "to": part["timestamp"].max().date().isoformat(),
            }
        )
    return pd.DataFrame(rows)


def run_experiment(
    config: GeneratorConfig | None = None,
    cost: CostModel = DEFAULT_COST,
    models: tuple[str, ...] = MODELS,
    strategies: tuple[str, ...] = STRATEGIES,
) -> ExperimentResult:
    """Train on the oldest 70 %, tune thresholds on the next 15 %, report on the newest 15 %."""
    cfg = config or GeneratorConfig()
    df = generate_transactions(cfg)
    train, val, test = time_split(df)
    x_train, x_val, x_test = (engineer_features(p) for p in (train, val, test))
    y_train, y_val, y_test = (p[TARGET].to_numpy() for p in (train, val, test))
    amt_val, amt_test = val["amount"].to_numpy(), test["amount"].to_numpy()

    rows, scores = [], {}
    for model in models:
        for strategy in strategies:
            pipe = build_pipeline(model, strategy, seed=cfg.seed)
            t0 = time.perf_counter()
            pipe.fit(x_train, y_train)
            fit_s = time.perf_counter() - t0
            s_val = pipe.predict_proba(x_val)[:, 1]
            s_test = pipe.predict_proba(x_test)[:, 1]
            scores[f"{model}/{strategy}"] = s_test

            t_cost = best_threshold_cost(y_val, s_val, amt_val, cost)
            t_f1 = best_threshold_f1(y_val, s_val)
            row: dict[str, object] = {"model": model, "strategy": strategy, "fit_s": fit_s}
            row.update(ranking_metrics(y_test, s_test))
            row["pr_auc_lo"], row["pr_auc_hi"] = bootstrap_pr_auc_ci(y_test, s_test, seed=cfg.seed)
            for label, thr in (("default", 0.5), ("f1", t_f1), ("cost", t_cost)):
                counts = confusion_at(y_test, s_test, thr)
                p, r, f1 = precision_recall_f1(counts)
                row[f"thr_{label}"] = thr
                row[f"precision_{label}"] = p
                row[f"recall_{label}"] = r
                row[f"f1_{label}"] = f1
                row[f"alerts_{label}"] = counts["tp"] + counts["fp"]
                row[f"cost_{label}"] = expected_cost(y_test, s_test, amt_test, thr, cost)
            rows.append(row)

    metrics = pd.DataFrame(rows).sort_values("pr_auc", ascending=False, ignore_index=True)
    return ExperimentResult(
        metrics=metrics,
        split_summary=_split_summary({"train": train, "validation": val, "test": test}),
        test_scores=scores,
        y_test=y_test,
        test_amounts=amt_test,
        no_model_cost=float(amt_test[y_test == 1].sum()),
    )
