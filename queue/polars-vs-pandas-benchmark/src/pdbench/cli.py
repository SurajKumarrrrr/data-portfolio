"""Command-line entry point: ``python -m pdbench.cli --rows 100000,1000000``."""

from __future__ import annotations

import argparse
from pathlib import Path

from pdbench.data import write_dataset
from pdbench.registry import ENGINES, TASKS
from pdbench.report import write_report
from pdbench.runner import Measurement, run_benchmark


def _int_list(value: str) -> list[int]:
    return [int(v.replace("_", "")) for v in value.split(",") if v]


def _str_list(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=_int_list, default=[100_000, 1_000_000],
                        help="comma-separated dataset sizes (order rows)")
    parser.add_argument("--repeats", type=int, default=5, help="timed runs per task")
    parser.add_argument("--warmup", type=int, default=1, help="untimed warm-up runs")
    parser.add_argument("--engines", type=_str_list, default=list(ENGINES),
                        help=f"subset of {','.join(ENGINES)}")
    parser.add_argument("--tasks", type=_str_list, default=[t.name for t in TASKS],
                        help="subset of task names")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    measurements: list[Measurement] = []
    for rows in args.rows:
        paths = write_dataset(rows, args.data_dir, seed=args.seed)
        print(f"== {rows:,} rows ({paths.orders.stat().st_size / 1e6:.1f} MB parquet)")
        results = run_benchmark(paths, repeats=args.repeats, warmup=args.warmup,
                                engines=args.engines, tasks=args.tasks)
        for m in results:
            flag = "" if m.valid else f"  INVALID: {m.note}"
            print(f"  {m.task:<26} {m.engine:<7} median {m.median_s * 1000:9.1f} ms{flag}")
        measurements += results
    report = write_report(measurements, args.out)
    print(f"\nReport written to {report}")
    return 0 if all(m.valid for m in measurements) else 1


if __name__ == "__main__":
    raise SystemExit(main())
