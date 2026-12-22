"""Command line entry point: ``python -m perflab.cli --rows 2000000``."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from perflab.experiments import LabConfig, run_all
from perflab.report import write


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the DuckDB query performance lab.")
    ap.add_argument("--rows", type=int, default=2_000_000, help="number of order rows")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeats", type=int, default=5, help="timed runs per query")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--data", type=Path, default=Path("data"), help="Parquet output folder")
    ap.add_argument("--out", type=Path, default=Path("reports"), help="report folder")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    cfg = LabConfig(
        rows=args.rows, seed=args.seed, data_dir=args.data,
        repeats=args.repeats, threads=args.threads,
    )
    results = run_all(cfg)
    json_path, md_path = write(results, args.out)
    print(md_path.read_text(encoding="utf-8"))
    print(f"Wrote {json_path} and {md_path} in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
