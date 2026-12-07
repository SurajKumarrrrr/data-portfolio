"""Command-line entry point: ``iot-anomaly --out reports``."""

from __future__ import annotations

import argparse
from pathlib import Path

from .generate import FleetConfig, generate_fleet
from .pipeline import comparison_table, run


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Synthetic CNC sensor anomaly-detection benchmark")
    p.add_argument("--machines", type=int, default=FleetConfig.n_machines)
    p.add_argument("--days", type=int, default=FleetConfig.days)
    p.add_argument("--train-days", type=int, default=FleetConfig.train_days)
    p.add_argument("--seed", type=int, default=FleetConfig.seed)
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--plot-machine", default=None, help="e.g. M03; writes a diagnostic PNG")
    p.add_argument("--export-data", type=Path, default=None, help="write readings/events CSV")
    args = p.parse_args(argv)

    cfg = FleetConfig(
        n_machines=args.machines, days=args.days, train_days=args.train_days, seed=args.seed
    )
    if args.export_data:
        readings, events = generate_fleet(cfg)
        args.export_data.mkdir(parents=True, exist_ok=True)
        readings.to_csv(args.export_data / "readings.csv", index=False)
        events.to_csv(args.export_data / "events.csv", index=False)

    results = run(cfg, args.out, args.plot_machine)
    d = results["data"]
    print(
        f"{d['rows']:,} readings | train {d['train_rows']:,} | test {d['test_rows']:,} | "
        f"{d['test_events']} test incidents ({d['test_anomalous_share']:.1%} of test readings)\n"
    )
    print(comparison_table(results))
    print(f"Reports written to {args.out}/")
    return 0
