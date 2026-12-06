"""Render a :class:`TableProfile` as a self-contained HTML report or JSON."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from html import escape
from importlib.resources import files
from pathlib import Path
from typing import Any

from jinja2 import Environment, select_autoescape
from markupsafe import Markup

from dataprof import __version__
from dataprof.profile import TableProfile


def human_bytes(n: float) -> str:
    """Format a byte count as KB/MB/GB."""
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"  # pragma: no cover


def svg_bars(hist: list[dict[str, Any]], width: int = 320, height: int = 90) -> Markup:
    """Inline SVG bar chart; no JavaScript or external assets needed."""
    if not hist:
        return Markup("")
    max_count = max(h["count"] for h in hist) or 1
    n = len(hist)
    gap = 1 if n > 12 else 3
    bar_w = max((width - gap * (n - 1)) / n, 1)
    rects = []
    for i, h in enumerate(hist):
        bar_h = (h["count"] / max_count) * (height - 4)
        x = i * (bar_w + gap)
        label = h.get("label") or f"{h.get('left')} – {h.get('right')}"
        rects.append(
            f'<rect x="{x:.1f}" y="{height - bar_h:.1f}" width="{bar_w:.1f}" '
            f'height="{bar_h:.1f}" rx="1.5"><title>{escape(str(label))}: '
            f'{h["count"]}</title></rect>'
        )
    return Markup(
        f'<svg class="bars" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="distribution">{"".join(rects)}</svg>'
    )


def _env() -> Environment:
    env = Environment(autoescape=select_autoescape(default=True))
    env.filters["bytes"] = human_bytes
    env.filters["bars"] = svg_bars
    env.filters["thousands"] = lambda v: f"{v:,}"
    return env


def render_html(profile: TableProfile) -> str:
    """Render the HTML report as a string."""
    template_src = files("dataprof").joinpath("templates/report.html.j2").read_text("utf-8")
    template = _env().from_string(template_src)
    return template.render(
        p=profile,
        version=__version__,
        generated=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
    )


def write_html(profile: TableProfile, path: str | Path) -> Path:
    """Write the HTML report to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(profile), encoding="utf-8")
    return path


def write_json(profile: TableProfile, path: str | Path) -> Path:
    """Write the machine-readable profile to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile.to_dict(), indent=2, default=str), encoding="utf-8")
    return path
