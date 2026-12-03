"""Turn measurements into a CSV, an environment record and a Markdown report."""

from __future__ import annotations

import json
import math
import os
import platform
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from pdbench.registry import TASKS
from pdbench.runner import REFERENCE_ENGINE, Measurement


def environment_info() -> dict[str, str]:
    """Versions and hardware that a benchmark result is only valid for."""
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": str(os.cpu_count()),
    }
    for pkg in ("pandas", "polars", "duckdb", "pyarrow", "numpy"):
        info[pkg] = version(pkg)
    return info


def to_frame(measurements: Sequence[Measurement]) -> pd.DataFrame:
    return pd.DataFrame([m.as_dict() for m in measurements])


def speedups(df: pd.DataFrame) -> pd.DataFrame:
    """Speed-up of each engine vs the reference engine (>1 = faster than pandas)."""
    wide = df.pivot_table(index=["rows", "task"], columns="engine", values="median_s")
    ref = wide[REFERENCE_ENGINE]
    return wide.apply(lambda col: ref / col)


def geometric_mean(values: Sequence[float]) -> float:
    values = [v for v in values if v > 0 and not math.isnan(v)]
    if not values:
        return float("nan")
    return math.exp(sum(math.log(v) for v in values) / len(values))


def _fmt_seconds(seconds: float) -> str:
    return f"{seconds * 1000:,.1f} ms" if seconds < 1 else f"{seconds:,.2f} s"


def markdown_report(df: pd.DataFrame, env: dict[str, str]) -> str:
    """Render one table per dataset size plus a geometric-mean summary."""
    engines = [e for e in df["engine"].unique()]
    task_order = {t.name: i for i, t in enumerate(TASKS)}
    speed = speedups(df)
    lines = ["# Benchmark results", ""]
    lines.append("Median wall-clock time per task (lower is better). "
                 f"Speed-up is relative to {REFERENCE_ENGINE}.")
    lines.append("")
    for rows in sorted(df["rows"].unique()):
        sub = df[df["rows"] == rows]
        lines.append(f"## {rows:,} order rows")
        lines.append("")
        header = ["task", *engines, *[f"{e} speed-up" for e in engines if e != REFERENCE_ENGINE],
                  "fastest", "valid"]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        for task in sorted(sub["task"].unique(), key=task_order.get):
            t = sub[sub["task"] == task].set_index("engine")
            cells = [task, *[_fmt_seconds(t.loc[e, "median_s"]) for e in engines]]
            cells += [f"{speed.loc[(rows, task), e]:.1f}x" for e in engines
                      if e != REFERENCE_ENGINE]
            cells.append(str(t["median_s"].idxmin()))
            cells.append("yes" if bool(t["valid"].all()) else "NO")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        gm = {e: geometric_mean(speed.loc[rows][e].tolist()) for e in engines
              if e != REFERENCE_ENGINE}
        lines.append("Geometric-mean speed-up vs pandas: "
                     + ", ".join(f"**{e} {v:.1f}x**" for e, v in gm.items()))
        lines.append("")
    invalid = df[~df["valid"]]
    if not invalid.empty:
        lines.append("## Validation failures")
        lines.append("")
        for _, r in invalid.iterrows():
            lines.append(f"- {r['engine']} / {r['task']} / {r['rows']:,}: {r['note']}")
        lines.append("")
    lines.append("## Environment")
    lines.append("")
    lines += [f"- {k}: {v}" for k, v in env.items()]
    lines.append("")
    return "\n".join(lines)


def write_report(measurements: Sequence[Measurement], out_dir: Path) -> Path:
    """Write ``results.csv``, ``environment.json`` and ``REPORT.md``; return the report path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = to_frame(measurements)
    env = environment_info()
    df.to_csv(out_dir / "results.csv", index=False)
    (out_dir / "environment.json").write_text(json.dumps(env, indent=2))
    report = out_dir / "REPORT.md"
    report.write_text(markdown_report(df, env))
    return report
