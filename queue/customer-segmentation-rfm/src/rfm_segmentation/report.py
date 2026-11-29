"""Charts (matplotlib, headless) and a Markdown report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .clustering import FEATURES  # noqa: E402

# categorical slots in fixed order (validated light-mode palette)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e5e5e5"


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def render_charts(result, out_dir: Path) -> list[Path]:
    """Create k-selection, segment-share and snake-plot PNGs."""
    paths = []

    k = result.k_table
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(k["k"], k["silhouette"], color=PALETTE[0], linewidth=2, marker="o", markersize=6)
    chosen = int(result.metrics["chosen_k"])
    best = k.loc[k["k"] == chosen].iloc[0]
    ax.axvspan(k["k"].min() - 0.3, 3.5, color=GRID, alpha=0.5, linewidth=0)
    ax.text(k["k"].min(), k["silhouette"].min(), "too coarse\nfor CRM", color=MUTED, fontsize=8)
    ax.annotate(
        f"chosen k={chosen}  ({best['silhouette']:.3f})",
        (best["k"], best["silhouette"]),
        xytext=(8, 6),
        textcoords="offset points",
        color=TEXT,
    )
    ax.set_xlabel("number of clusters k", color=MUTED)
    ax.set_title("Silhouette score by k", color=TEXT, loc="left")
    _style(ax)
    fig.tight_layout()
    paths.append(out_dir / "k_selection.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    prof = result.profiles.sort_values("revenue_share_pct")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    y = range(len(prof))
    h = 0.38
    ax.barh(
        [i + h / 2 + 0.01 for i in y],
        prof["customer_share_pct"],
        height=h,
        color=PALETTE[0],
        label="% of customers",
    )
    ax.barh(
        [i - h / 2 - 0.01 for i in y],
        prof["revenue_share_pct"],
        height=h,
        color=PALETTE[1],
        label="% of revenue",
    )
    ax.set_yticks(list(y), prof.index, color=TEXT)
    ax.set_title("Customer share vs revenue share per segment", color=TEXT, loc="left")
    ax.legend(frameon=False, loc="lower right")
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    paths.append(out_dir / "segment_share.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    cust = result.customers
    logged = np.log1p(cust[FEATURES].astype(float))
    z = (logged - logged.mean()) / logged.std()
    z["segment"] = cust["segment"]
    means = z.groupby("segment")[FEATURES].mean()
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for i, (seg, row) in enumerate(means.iterrows()):
        ax.plot(
            FEATURES,
            row.to_numpy(),
            color=PALETTE[i % len(PALETTE)],
            linewidth=2,
            marker="o",
            markersize=6,
            label=seg,
        )
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_ylabel("mean z-score of log1p(value)", color=MUTED)
    ax.set_title("Snake plot: segment profile vs average customer", color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    _style(ax)
    fig.tight_layout()
    paths.append(out_dir / "snake_plot.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths


def _md_table(df: pd.DataFrame) -> str:
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *body])


def render_markdown(result) -> str:
    """Human-readable report for a marketing/CRM audience."""
    m = result.metrics
    prof = result.profiles.reset_index()
    cross = pd.crosstab(result.customers["segment"], result.customers["persona"])
    lines = [
        "# Customer segmentation report (synthetic data)",
        "",
        f"- Transactions: {m['raw_rows']:,} raw rows, {m['dropped_rows']:,} removed in cleaning",
        f"- Customers segmented: {m['customers']:,}; revenue {m['total_revenue_eur']:,.0f} EUR",
        f"- KMeans k = {m['chosen_k']} (silhouette {m['silhouette']}, "
        f"seed stability ARI {m['stability_ari']})",
        f"- Agreement with hidden personas (ARI): KMeans {m['ari_vs_hidden_persona']}, "
        f"rule-based RFM grid {m['ari_rules_vs_hidden_persona']}",
        "",
        "## Segment profiles",
        "",
        _md_table(prof),
        "",
        "## Segments vs hidden personas (customer counts)",
        "",
        _md_table(cross.reset_index()),
        "",
        "![k selection](k_selection.png)",
        "![segment share](segment_share.png)",
        "![snake plot](snake_plot.png)",
        "",
    ]
    return "\n".join(lines)
