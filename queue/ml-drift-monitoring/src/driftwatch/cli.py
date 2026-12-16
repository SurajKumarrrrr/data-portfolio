"""Command line interface.

    driftwatch demo  --out reports [--config config/thresholds.toml] [--fail-on alert]
    driftwatch false-alarms [--seeds 20] [--batch-size 3000]
    driftwatch check --profile reports/profile.json --batch new.csv [--score-column score]

``--fail-on`` turns the monitor into a gate: the process exits with code 1 when any batch
reaches the given severity, so a scheduler or CI job can stop downstream retraining/serving.
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from driftwatch.config import load_config
from driftwatch.monitor import SEVERITY_ORDER, DriftMonitor
from driftwatch.pipeline import false_alarm_study, run_simulation, write_outputs
from driftwatch.profile import ReferenceProfile


def _exit_code(severity: str, fail_on: str) -> int:
    if fail_on == "none":
        return 0
    return 1 if SEVERITY_ORDER[severity] >= SEVERITY_ORDER[fail_on] else 0


def cmd_demo(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    result = run_simulation(cfg, seed=args.seed, weeks=args.weeks)
    report = write_outputs(result, args.out)
    print(json.dumps(result.summary(), indent=2))
    print(f"report written to {report}")
    overall = max((r.severity for r in result.reports), key=SEVERITY_ORDER.__getitem__, default="ok")
    return _exit_code(overall, args.fail_on)


def cmd_check(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    profile = ReferenceProfile.from_json(args.profile)
    batch = pd.read_csv(args.batch)
    scores = batch[args.score_column].to_numpy() if args.score_column in batch.columns else None
    report = DriftMonitor(profile, cfg).check(args.batch, batch, scores)
    for r in [*report.features, *([report.prediction] if report.prediction else [])]:
        print(f"{r.severity:5s}  {r.name:20s} PSI={r.psi:.3f}  {r.test} p={r.p_value:.2g}  {r.detail}")
    print(f"overall: {report.severity}")
    return _exit_code(report.severity, args.fail_on)


def cmd_false_alarms(args: argparse.Namespace) -> int:
    rates = false_alarm_study(load_config(args.config), n_seeds=args.seeds, n_per_week=args.batch_size)
    print(json.dumps(rates, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="driftwatch", description="Batch data and prediction drift monitoring")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="simulate 12 production weeks on synthetic credit data")
    demo.add_argument("--out", default="reports")
    demo.add_argument("--config", default=None)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--weeks", type=int, default=12)
    demo.add_argument("--fail-on", choices=["none", "warn", "alert"], default="none")
    demo.set_defaults(func=cmd_demo)

    check = sub.add_parser("check", help="check one CSV batch against a saved profile")
    check.add_argument("--profile", required=True)
    check.add_argument("--batch", required=True)
    check.add_argument("--config", default=None)
    check.add_argument("--score-column", default="score")
    check.add_argument("--fail-on", choices=["none", "warn", "alert"], default="none")
    check.set_defaults(func=cmd_check)

    fa = sub.add_parser("false-alarms", help="how often stable (no-drift) weeks get flagged under each policy")
    fa.add_argument("--config", default=None)
    fa.add_argument("--seeds", type=int, default=20)
    fa.add_argument("--batch-size", type=int, default=3_000)
    fa.set_defaults(func=cmd_false_alarms)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
