"""Human-readable Markdown report: a PSI heatmap-style table plus per-batch findings."""

from __future__ import annotations

from driftwatch.monitor import BatchReport
from driftwatch.profile import ReferenceProfile

ICON = {"ok": "", "warn": " ⚠️", "alert": " 🔴"}


def psi_table(reports: list[BatchReport]) -> str:
    """Rows = checks, columns = batches; each cell is PSI with a severity marker."""
    if not reports:
        return "_no batches_\n"
    names = [f.name for f in reports[0].features]
    if reports[0].prediction is not None:
        names.append("prediction_score")
    header = "| check | " + " | ".join(r.batch_id.replace("week_", "W") for r in reports) + " |"
    sep = "|---|" + "---:|" * len(reports)
    lines = [header, sep]
    for name in names:
        cells = []
        for r in reports:
            res = r.prediction if name == "prediction_score" else next(f for f in r.features if f.name == name)
            cells.append(f"{res.psi:.3f}{ICON[res.severity]}" if res else "-")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def performance_table(reports: list[BatchReport]) -> str:
    rows = [r for r in reports if r.performance is not None]
    if not rows:
        return "_no labels available yet_\n"
    lines = [
        "| reported in | labels of | AUC | Brier | observed default rate | mean score | gap | status |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        p = r.performance
        assert p is not None
        lines.append(
            f"| {r.batch_id} | {p.batch_id} | {p.auc:.3f} | {p.brier:.4f} | {p.observed_rate:.3f} | "
            f"{p.mean_score:.3f} | {p.calibration_gap:+.3f} | {p.severity}{ICON[p.severity]} |"
        )
    return "\n".join(lines) + "\n"


def render_markdown(reports: list[BatchReport], profile: ReferenceProfile) -> str:
    alpha = reports[0].alpha_effective if reports else 0.0
    parts = [
        "# Drift monitoring report\n",
        f"Baseline (reference holdout) AUC: **{profile.baseline.get('auc', float('nan')):.3f}**. "
        f"Statistical gate: p < {alpha:.4f} (Bonferroni-adjusted). Data is synthetic.\n",
        "## PSI per check and batch\n",
        "⚠️ = warn, 🔴 = alert (PSI above threshold *and* significant test).\n",
        psi_table(reports),
        "## Delayed-label performance\n",
        performance_table(reports),
        "## Findings per batch\n",
    ]
    for r in reports:
        flagged = r.flagged()
        perf_flag = r.performance is not None and r.performance.severity != "ok"
        if not flagged and not perf_flag:
            continue
        parts.append(f"### {r.batch_id} — {r.severity.upper()}\n")
        for f in flagged:
            parts.append(f"- **{f.name}** ({f.severity}): PSI {f.psi:.3f}, {f.test} p={f.p_value:.2g}; {f.detail}")
        if perf_flag and r.performance is not None:
            parts.append(f"- **performance** on labels of {r.performance.batch_id} ({r.performance.severity}): "
                         + "; ".join(r.performance.reasons))
        parts.append("")
    return "\n".join(parts) + "\n"
