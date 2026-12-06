"""Rule-based data-quality alerts derived from a :class:`TableProfile`.

Each rule is a small function so thresholds are easy to read, test and tune. Alerts
carry a severity so the CLI can be used as a CI gate (``--fail-on warning``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass

from dataprof.inference import SemanticType
from dataprof.profile import ColumnProfile, TableProfile

SEVERITY_ORDER = {"info": 0, "warning": 1, "error": 2}


@dataclass(frozen=True)
class Thresholds:
    """Tunable alert thresholds (percentages unless noted)."""

    missing_warning_pct: float = 5.0
    missing_error_pct: float = 50.0
    duplicate_rows_warning_pct: float = 0.5
    skew_abs: float = 2.0
    outliers_pct: float = 5.0
    high_cardinality_unique: int = 1000
    zeros_pct: float = 50.0


@dataclass(frozen=True)
class Alert:
    """A single finding."""

    severity: str
    rule: str
    column: str | None
    message: str


ColumnRule = Callable[[ColumnProfile, Thresholds], Iterator[Alert]]


def _missing(c: ColumnProfile, t: Thresholds) -> Iterator[Alert]:
    if c.semantic_type is SemanticType.EMPTY:
        yield Alert("error", "empty_column", c.name, "Column has no non-null values")
    elif c.missing_pct >= t.missing_error_pct:
        yield Alert("error", "missing", c.name, f"{c.missing_pct}% missing values")
    elif c.missing_pct >= t.missing_warning_pct:
        yield Alert("warning", "missing", c.name, f"{c.missing_pct}% missing values")


def _constant(c: ColumnProfile, t: Thresholds) -> Iterator[Alert]:
    if c.unique == 1 and c.count > 1:
        yield Alert("warning", "constant", c.name, "Column has a single distinct value")


def _unparseable(c: ColumnProfile, t: Thresholds) -> Iterator[Alert]:
    bad = c.details.get("unparseable", 0)
    if bad:
        yield Alert(
            "warning", "unparseable", c.name,
            f"{bad} value(s) could not be parsed as {c.semantic_type.value}",
        )


def _numeric_shape(c: ColumnProfile, t: Thresholds) -> Iterator[Alert]:
    if c.semantic_type is not SemanticType.NUMERIC:
        return
    d = c.details
    skew = d.get("skewness")
    if skew is not None and abs(skew) >= t.skew_abs:
        yield Alert("info", "skewed", c.name, f"Highly skewed distribution (skew={skew})")
    if d.get("iqr_outliers_pct", 0) >= t.outliers_pct:
        yield Alert(
            "info", "outliers", c.name,
            f"{d['iqr_outliers']} IQR outliers ({d['iqr_outliers_pct']}%)",
        )
    if d.get("zeros_pct", 0) >= t.zeros_pct:
        yield Alert("info", "zeros", c.name, f"{d['zeros_pct']}% zeros")


def _text_hygiene(c: ColumnProfile, t: Thresholds) -> Iterator[Alert]:
    d = c.details
    if d.get("leading_trailing_whitespace"):
        yield Alert(
            "warning", "whitespace", c.name,
            f"{d['leading_trailing_whitespace']} value(s) with leading/trailing whitespace",
        )
    if c.semantic_type is SemanticType.CATEGORICAL and d.get("case_or_whitespace_variants"):
        yield Alert(
            "warning", "inconsistent_categories", c.name,
            f"{d['case_or_whitespace_variants']} category label(s) differ only by "
            "case/whitespace",
        )
    if c.semantic_type is SemanticType.TEXT and c.unique >= t.high_cardinality_unique:
        yield Alert("info", "high_cardinality", c.name, f"{c.unique} distinct text values")


def _identifier(c: ColumnProfile, t: Thresholds) -> Iterator[Alert]:
    if c.semantic_type is SemanticType.IDENTIFIER:
        yield Alert("info", "identifier", c.name, "Looks like a unique identifier")


def _datetime_gaps(c: ColumnProfile, t: Thresholds) -> Iterator[Alert]:
    if c.semantic_type is SemanticType.DATETIME and c.details.get("empty_buckets"):
        d = c.details
        yield Alert(
            "warning", "datetime_gaps", c.name,
            f"{d['empty_buckets']} empty {d['bucket']}(s) between min and max date",
        )


COLUMN_RULES: list[ColumnRule] = [
    _missing, _constant, _unparseable, _numeric_shape, _text_hygiene, _identifier,
    _datetime_gaps,
]


def evaluate(profile: TableProfile, thresholds: Thresholds | None = None) -> list[Alert]:
    """Run all rules and return alerts sorted by severity (most severe first)."""
    t = thresholds or Thresholds()
    alerts: list[Alert] = []
    if profile.duplicate_rows_pct >= t.duplicate_rows_warning_pct and profile.duplicate_rows:
        alerts.append(Alert(
            "warning", "duplicate_rows", None,
            f"{profile.duplicate_rows} duplicate rows ({profile.duplicate_rows_pct}%)",
        ))
    for col in profile.columns:
        for rule in COLUMN_RULES:
            alerts.extend(rule(col, t))
    return sorted(alerts, key=lambda a: -SEVERITY_ORDER[a.severity])


def parse_ignore(spec: str) -> tuple[str, str | None]:
    """Parse ``rule`` or ``rule:column`` into a (rule, column) pair."""
    rule, _, column = spec.partition(":")
    if not rule:
        raise ValueError(f"Invalid ignore spec '{spec}', expected RULE or RULE:COLUMN")
    return rule, column or None


def filter_alerts(alerts: list[Alert], ignore: list[str] | None) -> list[Alert]:
    """Drop alerts matching any ``rule`` / ``rule:column`` spec (accepted known issues)."""
    if not ignore:
        return alerts
    specs = [parse_ignore(s) for s in ignore]
    return [
        a for a in alerts
        if not any(a.rule == r and (c is None or a.column == c) for r, c in specs)
    ]


def attach(profile: TableProfile, alerts: list[Alert]) -> TableProfile:
    """Store alerts on the profile (as plain dicts for JSON output)."""
    profile.alerts = [asdict(a) for a in alerts]
    return profile


def worst_severity(alerts: list[Alert]) -> str | None:
    """Highest severity present, or None if there are no alerts."""
    if not alerts:
        return None
    return max((a.severity for a in alerts), key=SEVERITY_ORDER.__getitem__)
