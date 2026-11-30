"""Write the experiment results as CSV, Markdown and charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from .evaluation import DEFAULT_COST, CostModel, expected_cost  # noqa: E402
from .pipeline import ExperimentResult  # noqa: E402

COLORS = {"baseline": "#6b7280", "class_weight": "#2563eb", "smote": "#d97706",
          "undersample": "#059669"}


def _fmt_table(result: ExperimentResult) -> str:
    m = result.metrics
    lines = [
        "| Model | Strategy | PR-AUC [95% CI] | ROC-AUC | Brier | Recall@P80 "
        "| F1 @0.5 | F1 @tuned | Cost @0.5 (EUR) | Cost @tuned (EUR) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in m.itertuples():
        lines.append(
            f"| {r.model} | {r.strategy} | {r.pr_auc:.3f} [{r.pr_auc_lo:.2f}, {r.pr_auc_hi:.2f}] "
            f"| {r.roc_auc:.3f} | {r.brier:.4f} "
            f"| {r.recall_at_p80:.3f} | {r.f1_default:.3f} | {r.f1_f1:.3f} "
            f"| {r.cost_default:,.0f} | {r.cost_cost:,.0f} |"
        )
    return "\n".join(lines)


def _threshold_table(result: ExperimentResult) -> str:
    lines = [
        "| Model | Strategy | Threshold | Precision | Recall | Alerts | Cost (EUR) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in result.metrics.itertuples():
        for label, name in (("default", "0.5 (default)"), ("cost", "cost-tuned")):
            lines.append(
                f"| {r.model} | {r.strategy} | {name} = {getattr(r, f'thr_{label}'):.3f} "
                f"| {getattr(r, f'precision_{label}'):.3f} | {getattr(r, f'recall_{label}'):.3f} "
                f"| {getattr(r, f'alerts_{label}')} | {getattr(r, f'cost_{label}'):,.0f} |"
            )
    return "\n".join(lines)


def plot_pr_curves(result: ExperimentResult, model: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    base_rate = result.y_test.mean()
    for key, scores in result.test_scores.items():
        m, strategy = key.split("/")
        if m != model:
            continue
        prec, rec, _ = precision_recall_curve(result.y_test, scores)
        ap = result.metrics.query("model == @m and strategy == @strategy")["pr_auc"].iloc[0]
        ax.plot(rec, prec, color=COLORS[strategy], lw=1.8, label=f"{strategy} (AP={ap:.3f})")
    ax.axhline(base_rate, color="#9ca3af", ls="--", lw=1, label=f"random ({base_rate:.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
           title=f"Precision-recall on test set - {model}")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_cost_curve(result: ExperimentResult, key: str, cost: CostModel, path: Path) -> None:
    scores = result.test_scores[key]
    grid = np.linspace(0.01, 0.99, 99)
    costs = [expected_cost(result.y_test, scores, result.test_amounts, t, cost) for t in grid]
    row = result.metrics.assign(key=result.metrics.model + "/" + result.metrics.strategy)
    tuned = row.loc[row.key == key, "thr_cost"].iloc[0]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(grid, costs, color="#2563eb", lw=1.8)
    ax.axvline(0.5, color="#6b7280", ls="--", lw=1, label="default 0.5")
    ax.axvline(tuned, color="#d97706", lw=1.4, label=f"tuned on validation ({tuned:.3f})")
    ax.axhline(result.no_model_cost, color="#dc2626", ls=":", lw=1, label="no model (all missed)")
    ax.set(xlabel="Decision threshold", ylabel="Total cost on test set (EUR)",
           title=f"Cost vs threshold - {key}")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_report(result: ExperimentResult, out_dir: Path, cost: CostModel = DEFAULT_COST) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    result.metrics.to_csv(out_dir / "metrics.csv", index=False)
    best = result.metrics.iloc[0]
    best_key = f"{best.model}/{best.strategy}"
    for model in result.metrics.model.unique():
        plot_pr_curves(result, model, out_dir / f"pr_curves_{model}.png")
    plot_cost_curve(result, best_key, cost, out_dir / "cost_curve.png")

    md = [
        "# Fraud detection on imbalanced data - results",
        "",
        "_Synthetic data, generated deterministically. Not real-world findings._",
        "",
        "## Splits (chronological)",
        "",
        result.split_summary.to_markdown(index=False),
        "",
        "## Test-set metrics (sorted by PR-AUC)",
        "",
        _fmt_table(result),
        "",
        f"Cost if no model is used (every fraud missed): EUR {result.no_model_cost:,.0f}.",
        f"Cost model: review EUR {cost.review_cost:.0f} per alert, "
        f"friction EUR {cost.false_positive_friction:.0f} per false alert, "
        "missed fraud = transaction amount.",
        "",
        "## Thresholds (tuned on validation, applied to test)",
        "",
        _threshold_table(result),
        "",
    ]
    path = out_dir / "results.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path
