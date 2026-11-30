"""CLI: ``python -m fraud_detection --out reports``."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .data import GeneratorConfig
from .evaluation import CostModel
from .pipeline import run_experiment
from .report import write_report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare imbalance strategies for fraud.")
    parser.add_argument("--transactions", type=int, default=120_000)
    parser.add_argument("--fraud-rate", type=float, default=0.008)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--review-cost", type=float, default=5.0)
    parser.add_argument("--fp-friction", type=float, default=10.0)
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)

    cfg = GeneratorConfig(
        n_transactions=args.transactions, fraud_rate=args.fraud_rate, seed=args.seed
    )
    cost = CostModel(review_cost=args.review_cost, false_positive_friction=args.fp_friction)
    result = run_experiment(cfg, cost)
    path = write_report(result, args.out, cost)

    cols = ["model", "strategy", "pr_auc", "pr_auc_lo", "pr_auc_hi", "roc_auc", "brier",
            "recall_at_p80", "f1_default", "f1_f1", "cost_default", "cost_cost", "fit_s"]
    with pd.option_context("display.width", 160, "display.precision", 4):
        print(result.split_summary.to_string(index=False))
        print()
        print(result.metrics[cols].to_string(index=False))
    print(f"\nNo-model cost: EUR {result.no_model_cost:,.0f}")
    print(f"Report written to {path}")


if __name__ == "__main__":
    main()
