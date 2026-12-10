"""Run the Athena SQL files locally with DuckDB against curated Parquet output.

The Glue table `trips` is emulated by a DuckDB view over the same Hive-style layout
(`trips/dt=YYYY-MM-DD/*.parquet`), with `dt` kept as a string exactly like the
Glue partition key. This catches SQL errors in CI without an AWS account.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd

SQL_DIR = Path(__file__).resolve().parents[1] / "sql"


def connect(curated_trips_dir: Path) -> duckdb.DuckDBPyConnection:
    """Return a DuckDB connection with a `trips` view mirroring the Glue table."""
    con = duckdb.connect()
    pattern = (curated_trips_dir / "*" / "*.parquet").as_posix().replace("'", "''")
    con.execute(
        f"CREATE VIEW trips AS SELECT * FROM read_parquet('{pattern}', "
        "hive_partitioning = true, hive_types = {'dt': 'VARCHAR'})"
    )
    return con


def run_queries(curated_trips_dir: Path, sql_dir: Path = SQL_DIR) -> dict[str, pd.DataFrame]:
    """Execute every .sql file in ``sql_dir`` and return results keyed by file stem."""
    con = connect(curated_trips_dir)
    try:
        return {
            path.stem: con.execute(path.read_text(encoding="utf-8")).df()
            for path in sorted(sql_dir.glob("*.sql"))
        }
    finally:
        con.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curated", type=Path, default=Path("data/curated/trips"))
    args = parser.parse_args(argv)
    for name, df in run_queries(args.curated).items():
        print(f"\n== {name} ({len(df)} rows)")
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
