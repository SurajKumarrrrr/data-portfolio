"""CLI: ``python -m rfm_segmentation --customers 4000 --seed 42 --out reports``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import run_pipeline, write_outputs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="RFM + KMeans customer segmentation")
    parser.add_argument("--customers", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=None, help="force k (default: by silhouette)")
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)

    result = run_pipeline(n_customers=args.customers, seed=args.seed, k=args.k)
    paths = write_outputs(result, args.out)
    print(json.dumps(result.metrics, indent=2))
    print(result.profiles.drop(columns="action").to_string())
    print(f"\nwrote {len(paths)} files to {args.out}/")


if __name__ == "__main__":
    main()
