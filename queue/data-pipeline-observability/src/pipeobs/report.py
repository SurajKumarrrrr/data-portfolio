"""Render a Markdown health report and a JSON metrics file."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from pipeobs.models import CheckResult

ICON = {"ok": "OK", "warn": "WARN", "fail": "FAIL", "skip": "-"}
CHECK_ORDER = ("schedule", "last_run", "freshness", "volume", "duration")


def health_table(results: list[CheckResult]) -> str:
    rows = ["| pipeline | " + " | ".join(CHECK_ORDER) + " |", "|---" * (len(CHECK_ORDER) + 1) + "|"]
    by_pipe: dict[str, dict[str, CheckResult]] = {}
    for r in results:
        by_pipe.setdefault(r.pipeline, {})[r.check] = r
    for pipe, checks in by_pipe.items():
        cells = [ICON[checks[c].status.value] if c in checks else "-" for c in CHECK_ORDER]
        rows.append(f"| {pipe} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def details(results: list[CheckResult]) -> str:
    lines = [f"- **{r.pipeline} / {r.check}** ({r.status.value}): {r.message}" for r in results]
    return "\n".join(lines)


def render_markdown(now: datetime, results: list[CheckResult], metrics: dict[str, Any] | None = None) -> str:
    parts = [
        "# Pipeline health report",
        f"Evaluated at {now:%Y-%m-%d %H:%M} UTC.",
        "## Current status",
        health_table(results),
        "## Check details",
        details(results),
    ]
    if metrics:
        inc = metrics["incidents"]
        summary = "\n".join(
            [
                f"- Incidents detected: {inc['detected']}/{inc['incidents']}, "
                f"median time to detect {inc['median_ttd_h']} h",
                f"- Notifications: {inc['notifications_fired']} fired, {inc['false_notifications']} false "
                f"(precision {inc['alert_precision']}), {inc['notifications_resolved']} resolved",
                f"- Dedup: {inc['non_ok_check_results']} non-OK check results -> {inc['notifications_fired']} "
                f"notifications ({inc['noise_reduction']:.0%} less noise)",
            ]
        )
        kind_rows = ["| incident kind | detected | median TTD (h) | first check to fire |", "|---|---|---|---|"]
        for kind, k in inc["by_kind"].items():
            first = ", ".join(f"{c} x{n}" for c, n in sorted(k["first_check"].items()))
            kind_rows.append(f"| {kind} | {k['detected']}/{k['incidents']} | {k['median_ttd_h']} | {first} |")
        abl_rows = ["| method | TP | FP | FN | precision | recall |", "|---|---|---|---|---|---|"]
        for name, v in metrics["volume_ablation"].items():
            abl_rows.append(f"| {name} | {v['tp']} | {v['fp']} | {v['fn']} | {v['precision']} | {v['recall']} |")
        parts += [
            "## Detection quality on the simulated history (synthetic data)",
            summary,
            "\n".join(kind_rows),
            "### Volume scoring ablation (one decision per successful load)",
            "\n".join(abl_rows),
        ]
    return "\n\n".join(parts) + "\n"


def write_reports(out_dir: str | Path, markdown: str, metrics: dict[str, Any]) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md_path, json_path = out / "health_report.md", out / "metrics.json"
    md_path.write_text(markdown, encoding="utf-8")
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return md_path, json_path
