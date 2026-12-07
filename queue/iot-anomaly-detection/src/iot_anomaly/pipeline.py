"""End-to-end run: generate -> split by time -> fit detectors -> evaluate -> report."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .detectors import (
    Detector,
    EnsembleDetector,
    FlatlineDetector,
    IsolationForestDetector,
    RollingZScoreDetector,
)
from .evaluate import event_metrics, group_alerts, point_metrics, recall_by_type
from .generate import FleetConfig, generate_fleet


def time_split(readings: pd.DataFrame, cfg: FleetConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split: first ``train_days`` for fitting, the rest for evaluation."""
    cutoff = pd.Timestamp(cfg.start) + pd.Timedelta(days=cfg.train_days)
    return readings[readings["timestamp"] < cutoff], readings[readings["timestamp"] >= cutoff]


def build_detectors(seed: int = 0) -> list[Detector]:
    return [
        RollingZScoreDetector(),
        IsolationForestDetector(seed=seed),
        FlatlineDetector(),
        EnsembleDetector(
            members=[
                RollingZScoreDetector(),
                IsolationForestDetector(seed=seed),
                FlatlineDetector(),
            ]
        ),
    ]


def run(cfg: FleetConfig, out_dir: Path | None = None, plot_machine: str | None = None) -> dict:
    """Run the full experiment and optionally write reports to ``out_dir``."""
    readings, events = generate_fleet(cfg)
    train, test = time_split(readings, cfg)
    test_events = events[events["split"] == "test"].reset_index(drop=True)
    test_mask = readings["timestamp"] >= test["timestamp"].min()
    machine_days = cfg.n_machines * (cfg.days - cfg.train_days)
    max_gap = pd.Timedelta(minutes=6 * cfg.freq_minutes)

    results: dict = {
        "config": asdict(cfg),
        "data": {
            "rows": int(len(readings)),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "test_anomalous_share": float(test["is_anomaly"].mean()),
            "test_events": int(len(test_events)),
        },
        "detectors": {},
    }
    outputs: dict[str, tuple[pd.Series, pd.DataFrame, pd.DataFrame]] = {}
    for det in build_detectors(cfg.seed):
        det.fit(train)
        # score the full history so trailing windows are warm at the test start
        scores = det.score(readings)[test_mask]
        flags = scores >= det.threshold_
        alerts = group_alerts(test, flags, max_gap)
        summary, per_event = event_metrics(test_events, alerts, machine_days)
        results["detectors"][det.name] = {
            **point_metrics(test["is_anomaly"], flags, scores),
            **summary,
            "recall_by_type": recall_by_type(per_event).round(3).to_dict(),
        }
        outputs[det.name] = (flags, alerts, per_event)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.json").write_text(json.dumps(results, indent=2, default=str))
        (out_dir / "comparison.md").write_text(comparison_table(results))
        flags, alerts, per_event = outputs["ensemble"]
        alerts.to_csv(out_dir / "alerts_ensemble.csv", index=False)
        per_event.to_csv(out_dir / "events_ensemble.csv", index=False)
        if plot_machine:
            from .plot import plot_machine as _plot

            _plot(test, flags, test_events, plot_machine, out_dir / f"{plot_machine}_test.png")
    return results


def comparison_table(results: dict) -> str:
    """Markdown table comparing detectors."""
    cols = [
        ("event_recall", "Event recall", "{:.0%}"),
        ("median_delay_min", "Median delay (min)", "{:.0f}"),
        ("false_alerts_per_machine_day", "False alerts / machine-day", "{:.2f}"),
        ("alert_precision", "Alert precision", "{:.0%}"),
        ("point_f1", "Point F1", "{:.2f}"),
        ("pr_auc", "PR-AUC", "{:.2f}"),
    ]
    lines = [
        "| Detector | " + " | ".join(c[1] for c in cols) + " |",
        "|---" * (len(cols) + 1) + "|",
    ]
    for name, m in results["detectors"].items():
        cells = [fmt.format(m[key]) for key, _, fmt in cols]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    types = sorted({t for m in results["detectors"].values() for t in m["recall_by_type"]})
    lines += ["", "| Detector | " + " | ".join(types) + " |", "|---" * (len(types) + 1) + "|"]
    for name, m in results["detectors"].items():
        cells = [f"{m['recall_by_type'].get(t, float('nan')):.0%}" for t in types]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
