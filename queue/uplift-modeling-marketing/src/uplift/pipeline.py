"""End-to-end run: generate data -> fit learners -> evaluate -> choose policy -> report.

Usage::

    python -m uplift.pipeline --n 50000 --seed 42 --out reports
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from uplift.data import FEATURES, generate_campaign, split_frame
from uplift.metrics import decile_table, qini_coefficient, qini_curve, uplift_at_k
from uplift.models import RandomScorer, ResponseModel, SLearner, TLearner, XLearner
from uplift.policy import (
    CampaignEconomics,
    choose_share,
    observed_incremental_profit,
    top_share_mask,
)

# Categorical slots 1-4 of the validated default palette; random baseline in grey.
COLORS = {
    "S-learner": "#257de0",
    "T-learner": "#f47230",
    "X-learner": "#00b894",
    "Response model": "#f2a600",
    "Random": "#8a8a8a",
}


def build_models(seed: int) -> list:
    return [
        SLearner(),
        TLearner(),
        XLearner(),
        ResponseModel(),
        RandomScorer(seed=seed),
    ]


def evaluate(n: int = 50_000, seed: int = 42, econ: CampaignEconomics | None = None) -> dict:
    """Run the full experiment and return a JSON-serialisable result dict."""
    econ = econ or CampaignEconomics()
    df = generate_campaign(n=n, seed=seed)
    train, val, test = split_frame(df, seed=seed)

    def arrays(frame: pd.DataFrame):
        return (
            frame[FEATURES].to_numpy(dtype=float),
            frame["treatment"].to_numpy(),
            frame["converted"].to_numpy(),
            frame["avg_basket_eur"].to_numpy(dtype=float),
        )

    X_tr, t_tr, y_tr, _ = arrays(train)
    X_va, t_va, y_va, b_va = arrays(val)
    X_te, t_te, y_te, b_te = arrays(test)
    true_ip_te = econ.expected_incremental_profit(
        test["p0"].to_numpy(), test["p1"].to_numpy(), b_te
    )

    results: dict = {
        "data": {
            "n_customers": n,
            "seed": seed,
            "n_train": len(train),
            "n_val": len(val),
            "n_test": len(test),
            "treated_share": round(float(df["treatment"].mean()), 4),
            "control_cr": round(float(df.loc[df.treatment == 0, "converted"].mean()), 4),
            "treated_cr": round(float(df.loc[df.treatment == 1, "converted"].mean()), 4),
            "true_ate": round(float(df["true_uplift"].mean()), 4),
            "share_negative_true_uplift": round(float((df["true_uplift"] < 0).mean()), 4),
        },
        "economics": econ.__dict__,
        "models": {},
        "curves": {},
        "deciles": {},
    }

    for model in build_models(seed):
        model.fit(X_tr, t_tr, y_tr)
        s_va, s_te = model.predict_uplift(X_va), model.predict_uplift(X_te)
        share, _ = choose_share(s_va, t_va, y_va, b_va, econ)
        mask = top_share_mask(s_te, share)
        x, q = qini_curve(s_te, t_te, y_te)
        results["curves"][model.name] = {"x": x.tolist(), "q": q.tolist()}
        results["deciles"][model.name] = decile_table(
            s_te, t_te, y_te, test["true_uplift"].to_numpy()
        )
        results["models"][model.name] = {
            "qini_coefficient": round(qini_coefficient(s_te, t_te, y_te), 5),
            "uplift_at_10pct": round(uplift_at_k(s_te, t_te, y_te, 0.1), 4),
            "uplift_at_30pct": round(uplift_at_k(s_te, t_te, y_te, 0.3), 4),
            "spearman_vs_true_uplift": round(
                float(pd.Series(s_te).corr(test["true_uplift"].reset_index(drop=True), "spearman")),
                4,
            ),
            "chosen_share_on_val": share,
            "test_profit_observed_eur": round(
                observed_incremental_profit(mask, t_te, y_te, b_te, econ), 2
            ),
            "test_profit_true_eur": round(float(true_ip_te[mask].sum()), 2),
        }

    everyone = np.ones(len(test), dtype=bool)
    results["baselines"] = {
        "target_everyone": {
            "test_profit_observed_eur": round(
                observed_incremental_profit(everyone, t_te, y_te, b_te, econ), 2
            ),
            "test_profit_true_eur": round(float(true_ip_te.sum()), 2),
        },
        "target_nobody": {"test_profit_observed_eur": 0.0, "test_profit_true_eur": 0.0},
        "oracle_true_uplift": {
            "share_targeted": round(float((true_ip_te > 0).mean()), 4),
            "test_profit_true_eur": round(float(true_ip_te[true_ip_te > 0].sum()), 2),
        },
    }
    return results


def write_reports(results: dict, out: Path) -> None:
    """Write metrics.json, model_comparison.md, decile CSVs and the Qini plot."""
    out.mkdir(parents=True, exist_ok=True)
    serialisable = {k: v for k, v in results.items() if k not in {"curves", "deciles"}}
    (out / "metrics.json").write_text(json.dumps(serialisable, indent=2))

    table = pd.DataFrame(results["models"]).T
    table.index.name = "model"
    (out / "model_comparison.md").write_text(table.to_markdown(floatfmt=".4g") + "\n")
    for name, deciles in results["deciles"].items():
        slug = name.lower().replace(" ", "_").replace("-", "_")
        deciles.round(4).to_csv(out / f"deciles_{slug}.csv", index=False)

    _plot_qini(results["curves"], out / "qini_curves.png")


def _plot_qini(curves: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    for name, c in curves.items():
        x, q = np.array(c["x"]), np.array(c["q"]) * 100
        style = {"linestyle": "--", "linewidth": 1.5} if name == "Random" else {"linewidth": 2}
        ax.plot(x * 100, q, color=COLORS.get(name, "#333333"), label=name, **style)
    ax.set_xlabel("Customers targeted, ranked by score (%)")
    ax.set_ylabel("Incremental conversions (% of customers)")
    ax.set_title("Qini curves on the test split (synthetic data)", loc="left")
    ax.grid(color="#e6e6e6", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)

    results = evaluate(n=args.n, seed=args.seed)
    write_reports(results, args.out)

    print(json.dumps(results["data"], indent=2))
    print(pd.DataFrame(results["models"]).T.to_string())
    print(json.dumps(results["baselines"], indent=2))
    print(f"Reports written to {args.out}/")


if __name__ == "__main__":
    main()
