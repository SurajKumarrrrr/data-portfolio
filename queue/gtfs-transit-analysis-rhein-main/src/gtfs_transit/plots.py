"""Static figures (matplotlib) for the report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
NEUTRAL = "#c2c2c2"
# Sequential blue ramp, dark = better service / shorter time.
SEQ = ["#0e3d7e", "#1b64be", "#338ced", "#6aabf1", "#b6d5f8"]
MODE_COLORS = {"rail": "#257de0", "subway": "#f47230", "tram": "#00b894", "bus": "#f2a600",
               "other": "#6a4ce2"}
BAND_ORDER = ["<=5 min", "<=10 min", "<=15 min", "<=30 min", ">30 min"]


def _style(ax, title: str, subtitle: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold", pad=18)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=9, color=INK_2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)


def _route_lines(ax, stops: pd.DataFrame, stop_times: pd.DataFrame, trips: pd.DataFrame) -> None:
    """Draw one representative stop pattern per route as a thin neutral line."""
    longest = (stop_times.groupby("trip_id").size().rename("n").reset_index()
               .merge(trips[["trip_id", "route_id"]], on="trip_id")
               .sort_values("n", ascending=False).drop_duplicates("route_id"))
    coords = stops.set_index("stop_id")[["stop_lon", "stop_lat"]]
    for trip_id in longest["trip_id"]:
        seq = stop_times.loc[stop_times["trip_id"] == trip_id, "stop_id"]
        xy = coords.loc[seq]
        ax.plot(xy["stop_lon"], xy["stop_lat"], color=NEUTRAL, lw=1, zorder=1)


def _map_axes(ax) -> None:
    ax.set_aspect(1 / np.cos(np.radians(50.1)))
    ax.grid(color=GRID, lw=0.5)
    ax.set_xlabel("longitude", fontsize=8, color=INK_2)
    ax.set_ylabel("latitude", fontsize=8, color=INK_2)


def _label_towns(ax, labels: dict[str, tuple[float, float]]) -> None:
    for name, (lat, lon) in labels.items():
        ax.annotate(name, (lon, lat), xytext=(5, 5), textcoords="offset points",
                    fontsize=8, color=INK, zorder=5)


def coverage_map(levels: pd.DataFrame, pop: pd.DataFrame, stops: pd.DataFrame,
                 stop_times: pd.DataFrame, trips: pd.DataFrame,
                 labels: dict[str, tuple[float, float]], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.scatter(pop["lon"], pop["lat"], s=0.4, color="#dddddd", zorder=0, rasterized=True)
    _route_lines(ax, stops, stop_times, trips)
    served = levels[levels["daily_departures"] > 0]
    for band, color in zip(BAND_ORDER, SEQ, strict=True):
        sub = served[served["headway_band"] == band]
        ax.scatter(sub["stop_lon"], sub["stop_lat"], s=22, color=color, edgecolor="white",
                   linewidth=0.6, zorder=3, label=f"{band} ({len(sub)} stops)")
    _label_towns(ax, labels)
    _map_axes(ax)
    _style(ax, "Best daytime headway per stop",
           "Shortest median wait of any line, 07:00-19:00. Grey dots: synthetic residents.")
    ax.legend(loc="lower right", fontsize=8, frameon=False, title="headway",
              title_fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def travel_time_map(levels: pd.DataFrame, travel_min: pd.Series, origin_name: str,
                    depart_label: str, labels: dict[str, tuple[float, float]],
                    stops: pd.DataFrame, stop_times: pd.DataFrame, trips: pd.DataFrame,
                    path: Path) -> Path:
    bins = [(15, "<=15 min"), (30, "<=30 min"), (45, "<=45 min"), (60, "<=60 min"),
            (90, "<=90 min")]
    df = levels.set_index("stop_id").join(travel_min.rename("tt")).reset_index()
    df = df[df["daily_departures"] > 0]
    fig, ax = plt.subplots(figsize=(9, 8))
    _route_lines(ax, stops, stop_times, trips)
    lower = -np.inf
    for (upper, label), color in zip(bins, SEQ, strict=True):
        sub = df[(df["tt"] > lower) & (df["tt"] <= upper)]
        ax.scatter(sub["stop_lon"], sub["stop_lat"], s=22, color=color, edgecolor="white",
                   linewidth=0.6, zorder=3, label=f"{label} ({len(sub)})")
        lower = upper
    rest = df[~(df["tt"] <= bins[-1][0])]
    ax.scatter(rest["stop_lon"], rest["stop_lat"], s=18, color=NEUTRAL, zorder=2,
               label=f">90 min / not reached ({len(rest)})")
    _label_towns(ax, labels)
    _map_axes(ax)
    _style(ax, f"Travel time from {origin_name}",
           f"Earliest arrival (Connection Scan), departing {depart_label}, 2-min changes.")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def departures_profile(profiles: dict[str, pd.DataFrame], path: Path) -> Path:
    """Small multiples: departures per hour by mode, one panel per day type."""
    fig, axes = plt.subplots(1, len(profiles), figsize=(11, 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (title, table) in zip(axes, profiles.items(), strict=True):
        for mode in table.columns:
            ax.plot(table.index, table[mode], color=MODE_COLORS.get(mode, INK), lw=2,
                    label=mode)
            peak_hour = table[mode].idxmax()
            ax.annotate(mode, (peak_hour, table[mode].max()), xytext=(0, 5),
                        textcoords="offset points", fontsize=8, color=INK, ha="center")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_xlabel("hour of service day", fontsize=8, color=INK_2)
        ax.set_xticks(range(4, 26, 4))
        _style(ax, title)
    axes[0].set_ylabel("boardable departures", fontsize=8, color=INK_2)
    axes[-1].legend(loc="upper right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
