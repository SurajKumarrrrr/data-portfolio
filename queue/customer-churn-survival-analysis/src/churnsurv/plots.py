"""Matplotlib figures for the report (headless backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PALETTE = ["#2563eb", "#ea580c", "#16a34a", "#9333ea"]


def km_curves(groups: dict, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for color, (label, info) in zip(PALETTE, groups.items(), strict=False):
        t = info["_km"].table
        times = [0.0, *t["time"].tolist()]
        ax.step(times, [1.0, *t["survival"].tolist()], where="post", color=color,
                label=f"{label} (n={info['n']})")
        ax.fill_between(times, [1.0, *t["ci_lower"].tolist()], [1.0, *t["ci_upper"].tolist()],
                        step="post", color=color, alpha=0.15)
    ax.set(title=title, xlabel="Tenure (months)", ylabel="Share still subscribed", ylim=(0, 1.02))
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def hazard_ratios(hr: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    y = range(len(hr))
    ax.errorbar(hr["hr"], y, xerr=[hr["hr"] - hr["hr_lower_95"], hr["hr_upper_95"] - hr["hr"]],
                fmt="o", color=PALETTE[0], capsize=3, label="Cox estimate (95% CI)")
    ax.scatter(hr["true_hr"], y, marker="x", color=PALETTE[1], zorder=3, label="True HR")
    ax.axvline(1.0, color="grey", lw=1, ls="--")
    ax.set_yticks(list(y), hr.index)
    ax.set_xscale("log")
    ax.set(title="Cox hazard ratios vs generator truth", xlabel="Hazard ratio (log scale)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def calibration(calib: pd.DataFrame, horizon: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=1)
    ax.plot(calib["predicted_survival"], calib["observed_km_survival"], "o-", color=PALETTE[0])
    lo = min(calib["predicted_survival"].min(), calib["observed_km_survival"].min()) - 0.05
    ax.set(xlim=(lo, 1), ylim=(lo, 1), xlabel=f"Predicted S({horizon:g})",
           ylabel=f"Kaplan-Meier S({horizon:g})", title="Calibration by risk quintile (test)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
