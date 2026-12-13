"""Integrity checks for an SCD Type 2 table and reconciliation against the source."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date

import duckdb
import pandas as pd

from scd2.loader import SOURCE_COLUMNS, as_of

# Each check returns the violating rows; an empty result means the check passes.
CHECKS: dict[str, str] = {
    "unique_surrogate_key": """
        SELECT customer_sk, count(*) AS n FROM dim_customer
        GROUP BY customer_sk HAVING count(*) > 1""",
    "one_current_row_per_key": """
        SELECT customer_id, count(*) FILTER (WHERE is_current) AS n_current
        FROM dim_customer GROUP BY customer_id
        HAVING count(*) FILTER (WHERE is_current) <> 1""",
    "valid_interval": """
        SELECT * FROM dim_customer WHERE valid_from >= valid_to""",
    "current_rows_open_ended": """
        SELECT * FROM dim_customer
        WHERE is_current <> (valid_to = DATE '9999-12-31')""",
    "no_gaps_or_overlaps": """
        SELECT * FROM (
            SELECT customer_id, valid_from,
                   lag(valid_to) OVER (PARTITION BY customer_id ORDER BY valid_from) AS prev_to
            FROM dim_customer
        ) WHERE prev_to IS NOT NULL AND prev_to <> valid_from""",
    "no_consecutive_duplicate_versions": """
        SELECT * FROM (
            SELECT customer_id, row_hash, is_deleted,
                   lag(row_hash)   OVER w AS prev_hash,
                   lag(is_deleted) OVER w AS prev_deleted
            FROM dim_customer
            WINDOW w AS (PARTITION BY customer_id ORDER BY valid_from)
        ) WHERE prev_hash = row_hash AND prev_deleted = is_deleted""",
    "type1_consistent_across_versions": """
        SELECT customer_id FROM dim_customer
        GROUP BY customer_id HAVING count(DISTINCT name) > 1""",
}


@dataclass(frozen=True)
class CheckResult:
    name: str
    violations: int

    @property
    def passed(self) -> bool:
        return self.violations == 0


def run_checks(con: duckdb.DuckDBPyConnection) -> list[CheckResult]:
    """Run every integrity check and return the number of violating rows for each."""
    results = []
    for name, sql in CHECKS.items():
        n = con.execute(f"SELECT count(*) FROM ({sql})").fetchone()[0]
        results.append(CheckResult(name=name, violations=int(n)))
    return results


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same normalisation as the staging SQL, for like-for-like comparison."""
    out = df[SOURCE_COLUMNS].astype("string").copy()
    for col in SOURCE_COLUMNS:
        out[col] = out[col].str.strip()
    out["email"] = out["email"].str.lower()
    for col in ["email", "city", "segment"]:
        out[col] = out[col].mask(out[col] == "")
    return out.sort_values("customer_id").reset_index(drop=True)


def reconcile(
    con: duckdb.DuckDBPyConnection, snapshots: Iterable[tuple[date, pd.DataFrame]]
) -> dict[date, int]:
    """Rebuild every snapshot from the dimension (point-in-time) and count mismatched keys.

    Type 2 columns must match the snapshot of that day exactly. ``name`` is Type 1, so it
    is compared with the *latest* known name of the key instead.
    """
    latest_name = con.execute(
        "SELECT customer_id, name FROM dim_customer WHERE is_current"
    ).df().set_index("customer_id")["name"]
    mismatches: dict[date, int] = {}
    for day, snap in snapshots:
        expected = normalize(snap)
        expected["name"] = expected["customer_id"].map(latest_name).astype("string")
        actual = normalize(as_of(con, day))
        merged = expected.merge(actual, on="customer_id", how="outer",
                                suffixes=("_exp", "_act"), indicator=True)
        bad = merged["_merge"] != "both"
        for col in ["name", "email", "city", "segment"]:
            exp, act = merged[f"{col}_exp"], merged[f"{col}_act"]
            same = (exp == act).fillna(False) | (exp.isna() & act.isna())
            bad |= ~same.astype(bool)
        mismatches[day] = int(bad.sum())
    return mismatches
