"""Diagnostic plot: one machine's test period with incidents and alerts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PANELS = (
    ("temperature_c", "Temperature (°C)"),
    ("vibration_mm_s", "Vibration (mm/s)"),
    ("pressure_bar", "Pressure (bar)"),
)
EVENT_COLOURS = {
    "spike": "#d1495b",
    "drift": "#edae49",
    "stuck": "#7b5ea7",
    "pressure_drop": "#00798c",
}


def plot_machine(
    test: pd.DataFrame,
    flags: pd.Series,
    events: pd.DataFrame,
    machine_id: str,
    path: Path,
) -> Path:
    """Plot three sensors for ``machine_id``; shade true incidents, mark flagged readings."""
    mask = (test["machine_id"] == machine_id).to_numpy()
    d = test[mask]
    f = flags.to_numpy()[mask]
    evs = events[events["machine_id"] == machine_id]

    fig, axes = plt.subplots(len(PANELS), 1, figsize=(12, 7), sharex=True)
    for ax, (col, label) in zip(axes, PANELS, strict=True):
        ax.plot(d["timestamp"], d[col], lw=0.6, color="#4a4a4a")
        ax.scatter(d["timestamp"][f], d[col][f], s=10, color="#d62728", zorder=3, label="alert")
        for ev in evs.itertuples():
            ax.axvspan(ev.start, ev.end, color=EVENT_COLOURS[ev.anomaly_type], alpha=0.25)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.4) for c in EVENT_COLOURS.values()]
    axes[0].legend(
        handles + [axes[0].collections[0]],
        list(EVENT_COLOURS) + ["alert (ensemble)"],
        ncol=5,
        fontsize=8,
        loc="upper left",
    )
    axes[0].set_title(f"{machine_id} - test period (synthetic data)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path
