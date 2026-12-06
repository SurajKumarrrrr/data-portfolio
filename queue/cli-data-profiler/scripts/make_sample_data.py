"""Write the synthetic orders dataset to data/ as CSV and Parquet.

Usage: python scripts/make_sample_data.py [--rows 50000] [--seed 7]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dataprof.synthetic import make_orders


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    messy = make_orders(args.rows, args.seed, inject=True)
    clean = make_orders(args.rows, args.seed, inject=False)
    messy.to_csv(args.out / "orders.csv", index=False)
    messy.to_parquet(args.out / "orders.parquet", index=False)
    clean.to_csv(args.out / "orders_clean.csv", index=False)
    for name in ("orders.csv", "orders.parquet", "orders_clean.csv"):
        size = (args.out / name).stat().st_size / 1024
        print(f"wrote {args.out / name} ({size:,.0f} KB)")


if __name__ == "__main__":
    main()
