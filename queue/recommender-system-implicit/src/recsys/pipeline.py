"""End-to-end run: generate data → split → tune ALS on validation → compare models on test.

Usage: ``python -m recsys.pipeline [--out output] [--k 10] [--quick]``
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.data import SyntheticConfig, generate_interactions
from recsys.evaluate import EvalResult, fit_and_evaluate
from recsys.models import ALSRecommender, ItemKNNRecommender, PopularityRecommender
from recsys.preprocess import (
    aggregate_events,
    build_matrix,
    confidence,
    filter_min_interactions,
    ground_truth,
    temporal_leave_last_out,
)

log = logging.getLogger("recsys")

GRID = {"factors": [8, 16, 32], "regularization": [1.0, 10.0, 50.0], "alpha": [1.0, 5.0, 20.0]}
QUICK_GRID = {"factors": [16], "regularization": [1.0], "alpha": [20.0]}


def to_markdown(df: pd.DataFrame) -> str:
    """Minimal Markdown table (avoids an extra 'tabulate' dependency)."""
    header = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *body]) + "\n"


def tune_als(
    train_df: pd.DataFrame, n_users: int, n_items: int, grid: dict, k: int, iterations: int
) -> tuple[dict, list[dict]]:
    """Grid search on a validation split carved out of *train* (test stays untouched)."""
    fit_df, val_df = temporal_leave_last_out(train_df, n_test=2)
    fit_m = build_matrix(fit_df, n_users, n_items)
    truth = ground_truth(val_df)
    rows = []
    for factors, reg, alpha in itertools.product(
        grid["factors"], grid["regularization"], grid["alpha"]
    ):
        model = ALSRecommender(factors=factors, regularization=reg, iterations=iterations)
        res = fit_and_evaluate(model, confidence(fit_m, alpha=alpha), fit_m, truth, k=k)
        rows.append({"factors": factors, "regularization": reg, "alpha": alpha, **res.as_dict()})
        log.info(
            "val factors=%d reg=%.1f alpha=%.0f ndcg@%d=%.4f", factors, reg, alpha, k, res.ndcg
        )
    best = max(rows, key=lambda r: r["ndcg"])
    return {key: best[key] for key in ("factors", "regularization", "alpha")}, rows


def run(out_dir: Path, k: int = 10, quick: bool = False) -> dict:
    cfg = SyntheticConfig(n_users=400, n_items=200) if quick else SyntheticConfig()
    iterations = 5 if quick else 15
    events, items = generate_interactions(cfg)
    agg = filter_min_interactions(aggregate_events(events), min_user=5, min_item=5)
    train_df, test_df = temporal_leave_last_out(agg, n_test=3)
    n_users, n_items = cfg.n_users, cfg.n_items
    train = build_matrix(train_df, n_users, n_items)
    truth = ground_truth(test_df)

    density = train.nnz / (agg["user_id"].nunique() * agg["item_id"].nunique())
    stats = {
        "events": len(events),
        "user_item_pairs": len(agg),
        "users": int(agg["user_id"].nunique()),
        "items": int(agg["item_id"].nunique()),
        "train_pairs": len(train_df),
        "test_pairs": len(test_df),
        "test_users": len(truth),
        "train_density": round(float(density), 4),
    }
    log.info("data: %s", stats)

    best, grid_rows = tune_als(
        train_df, n_users, n_items, QUICK_GRID if quick else GRID, k, iterations
    )
    log.info("best ALS params on validation: %s", best)

    results: list[EvalResult] = [
        fit_and_evaluate(PopularityRecommender(), train, train, truth, k=k),
        fit_and_evaluate(ItemKNNRecommender(n_neighbors=50), train, train, truth, k=k),
    ]
    als = ALSRecommender(
        factors=int(best["factors"]), regularization=best["regularization"], iterations=iterations
    )
    results.append(fit_and_evaluate(als, confidence(train, alpha=best["alpha"]), train, truth, k=k))

    # Qualitative sanity check: do ALS neighbours share the seed item's category?
    cat = items.set_index("item_id")["category"]
    popular = np.argsort(-np.asarray((train > 0).sum(axis=0)).ravel())[:50]
    same_cat = [
        float(np.mean(cat.loc[als.similar_items(int(i), k=10)].to_numpy() == cat.loc[int(i)]))
        for i in popular
    ]

    report = {
        "config": {"k": k, "quick": quick, "seed": cfg.seed, "iterations": iterations},
        "data": stats,
        "best_als_params": best,
        "validation_grid": grid_rows,
        "test_results": [r.as_dict() for r in results],
        "als_loss_history": [round(x, 1) for x in als.loss_history_],
        "als_similar_items_same_category_rate": round(float(np.mean(same_cat)), 4),
        "category_base_rate": round(float((cat.value_counts(normalize=True) ** 2).sum()), 4),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(report, indent=2))
    table = pd.DataFrame(report["test_results"]).set_index("model")
    (out_dir / "results.md").write_text(to_markdown(table.reset_index()))
    print(table.to_string())
    print(f"best ALS params: {best}")
    print(f"ALS similar-items same-category rate: {report['als_similar_items_same_category_rate']}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("output"))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--quick", action="store_true", help="small data + 1 grid point")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.out, k=args.k, quick=args.quick)


if __name__ == "__main__":
    main()
