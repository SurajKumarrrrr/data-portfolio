"""Static choropleth maps (matplotlib via GeoPandas)."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# Diverging: red (worse) <-> neutral grey <-> blue (better).
DIVERGING = LinearSegmentedColormap.from_list("gap", ["#c62f30", "#ec4647", "#efefef", "#257de0", "#1a5fb0"])
LISA_COLOURS = {
    "LL": "#ec4647",  # cold spot: low supply surrounded by low supply
    "LH": "#f5a3a3",
    "HL": "#9cc3ef",
    "HH": "#257de0",  # hot spot
    "ns": "#e3e3e3",
}
LISA_LABELS = {
    "LL": "Cold spot (low-low)",
    "LH": "Low among high",
    "HL": "High among low",
    "HH": "Hot spot (high-high)",
    "ns": "Not significant",
}


def _base(title: str) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(6.5, 8.2))
    ax.set_axis_off()
    ax.set_title(title, fontsize=11, loc="left")
    return fig, ax


def _save(fig: plt.Figure, path: Path, note: str) -> Path:
    fig.text(0.02, 0.015, note, fontsize=7.5, color="#555555")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def sequential_map(gdf: gpd.GeoDataFrame, column: str, title: str, path: Path, note: str) -> Path:
    """Quintile-classed single-hue map (classes need ``mapclassify``)."""
    fig, ax = _base(title)
    gdf.plot(
        column=column,
        ax=ax,
        cmap="Blues",
        scheme="quantiles",
        k=5,
        legend=True,
        edgecolor="white",
        linewidth=0.25,
        missing_kwds={"color": "#e3e3e3"},
        legend_kwds={
            "loc": "lower left",
            "fontsize": 7.5,
            "title": "quintiles",
            "frameon": False,
            "fmt": "{:.1f}",
        },
    )
    return _save(fig, path, note)


def diverging_map(gdf: gpd.GeoDataFrame, column: str, title: str, path: Path, note: str) -> Path:
    fig, ax = _base(title)
    vals = gdf[column]
    lim = float(max(abs(vals.min()), abs(vals.max())))
    gdf.plot(
        column=column,
        ax=ax,
        cmap=DIVERGING,
        norm=TwoSlopeNorm(0, -lim, lim),
        legend=True,
        edgecolor="white",
        linewidth=0.25,
        legend_kwds={"shrink": 0.5, "label": "z-score (0 = average)"},
    )
    return _save(fig, path, note)


def lisa_map(gdf: gpd.GeoDataFrame, column: str, title: str, path: Path, note: str) -> Path:
    fig, ax = _base(title)
    colours = gdf[column].map(LISA_COLOURS)
    gdf.plot(color=colours, ax=ax, edgecolor="white", linewidth=0.25)
    present = [k for k in LISA_COLOURS if (gdf[column] == k).any()]
    handles = [
        Patch(facecolor=LISA_COLOURS[k], label=f"{LISA_LABELS[k]} ({(gdf[column] == k).sum()})")
        for k in present
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=7.5, frameon=False)
    return _save(fig, path, note)
