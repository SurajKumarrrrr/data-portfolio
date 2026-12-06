"""Measure how well dataprof's alerts recover the issues planted in the synthetic data.

Compares warning/error alerts against ``INJECTED_ISSUES`` and reports precision/recall,
plus the alert count on the clean variant (should be zero warnings/errors), and timing.

Usage: python scripts/evaluate_alerts.py [--rows 50000]
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

from dataprof.alerts import evaluate, filter_alerts
from dataprof.io import load_table
from dataprof.profile import profile_table
from dataprof.synthetic import INJECTED_ISSUES, make_orders


def found_issues(
    path: Path, sample: int | None = None, ignore: list[str] | None = None
) -> tuple[set, float, int]:
    start = time.perf_counter()
    table = load_table(path, sample_rows=sample)
    profile = profile_table(table)
    alerts = filter_alerts(evaluate(profile), ignore)
    secs = time.perf_counter() - start
    found = {(a.column, a.rule) for a in alerts if a.severity in {"warning", "error"}}
    return found, secs, len(alerts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=50_000)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        messy, clean = tmpdir / "orders.csv", tmpdir / "orders_clean.csv"
        messy_df = make_orders(args.rows, inject=True)
        messy_df.to_csv(messy, index=False)
        make_orders(args.rows, inject=False).to_csv(clean, index=False)
        messy_df.to_parquet(tmpdir / "orders.parquet", index=False)

        found, secs, n_all = found_issues(messy)
        tp = found & INJECTED_ISSUES
        fp = found - INJECTED_ISSUES
        fn = INJECTED_ISSUES - found
        print(f"messy CSV ({len(messy_df):,} rows): {secs:.2f}s, {n_all} alerts total")
        print(f"  injected issues: {len(INJECTED_ISSUES)}  detected: {len(tp)}")
        print(f"  recall    = {len(tp) / len(INJECTED_ISSUES):.2f}")
        print(f"  precision = {len(tp) / len(found):.2f}" if found else "  precision = n/a")
        for issue in sorted(fn, key=str):
            print(f"  MISSED: {issue}")
        for issue in sorted(fp, key=str):
            print(f"  FALSE POSITIVE: {issue}")

        ifound, _, _ = found_issues(messy, ignore=["missing:review_text"])
        print(f"  with --ignore missing:review_text: precision = "
              f"{len(ifound & INJECTED_ISSUES) / len(ifound):.2f}, "
              f"recall = {len(ifound & INJECTED_ISSUES) / len(INJECTED_ISSUES):.2f}")

        _, psecs, _ = found_issues(tmpdir / "orders.parquet")
        print(f"messy Parquet: {psecs:.2f}s")

        sfound, ssecs, _ = found_issues(messy, sample=10_000)
        print(f"messy CSV, --sample 10000: {ssecs:.2f}s, "
              f"recall = {len(sfound & INJECTED_ISSUES) / len(INJECTED_ISSUES):.2f}")
        for issue in sorted(INJECTED_ISSUES - sfound, key=str):
            print(f"  MISSED with sampling: {issue}")

        cfound, csecs, c_all = found_issues(clean, ignore=["missing:review_text"])
        print(f"clean CSV (with the same --ignore): {csecs:.2f}s, {c_all} alerts total, "
              f"{len(cfound)} warning/error alerts {sorted(cfound, key=str)}")


if __name__ == "__main__":
    main()
