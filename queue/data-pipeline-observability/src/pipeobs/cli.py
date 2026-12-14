"""Command-line entry point: ``python -m pipeobs {demo,check}``."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pipeobs.alerting import AlertManager, Notifier, RecordingNotifier, WebhookNotifier
from pipeobs.checks import run_checks
from pipeobs.config import load_config
from pipeobs.evaluate import replay, score_incidents, volume_ablation, worst
from pipeobs.models import Severity
from pipeobs.report import health_table, render_markdown, write_reports
from pipeobs.simulate import simulate
from pipeobs.store import MetadataStore

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "pipelines.toml"


def cmd_demo(args: argparse.Namespace) -> int:
    db = Path(args.db)
    if db.exists():
        db.unlink()  # the demo is a reproducible replay, always start clean
    store = MetadataStore(db)
    configs = load_config(args.config)
    sim = simulate(store, days=args.days, seed=args.seed)
    print(f"Simulated {args.days} days x {len(configs)} pipelines, {len(sim.incidents)} labelled incidents")

    log = replay(store, configs, sim.start + timedelta(days=sim.warmup_days), sim.end)
    metrics = {
        "seed": args.seed,
        "days": args.days,
        "incidents": score_incidents(log, sim.incidents),
        "volume_ablation": volume_ablation(store, configs, sim),
    }
    final_now = sim.end
    final = run_checks(store, configs, final_now)
    md_path, json_path = write_reports(args.out, render_markdown(final_now, final, metrics), metrics)

    inc = metrics["incidents"]
    print(f"Detected {inc['detected']}/{inc['incidents']} incidents, median TTD {inc['median_ttd_h']} h")
    print(
        f"Notifications: {inc['notifications_fired']} fired ({inc['false_notifications']} false), "
        f"{inc['suppressed_by_dedup']} suppressed by dedup"
    )
    for name, v in metrics["volume_ablation"].items():
        print(f"  volume[{name}]: precision={v['precision']} recall={v['recall']} fp={v['fp']}")
    print(f"Wrote {md_path} and {json_path}")
    store.close()
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    store = MetadataStore(args.db)
    configs = load_config(args.config)
    now = datetime.fromisoformat(args.now) if args.now else datetime.now(UTC)
    results = run_checks(store, configs, now)
    print(health_table(results))
    url = args.webhook or os.environ.get("PIPEOBS_WEBHOOK_URL")
    notifier: Notifier = WebhookNotifier(url) if url else RecordingNotifier()
    outcome = AlertManager(store, notifier).process(results, now)
    print(f"\nfired={len(outcome.fired)} resolved={len(outcome.resolved)} suppressed={len(outcome.suppressed)}")
    if not url and (outcome.fired or outcome.resolved):
        print("(no webhook configured; notifications were not sent)")
    store.close()
    return 1 if worst(results) is Severity.FAIL else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pipeobs", description="Data pipeline observability")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="simulate history, replay checks, score detection")
    demo.add_argument("--db", default="data/demo.db")
    demo.add_argument("--config", default=str(DEFAULT_CONFIG))
    demo.add_argument("--days", type=int, default=90)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--out", default="reports")
    demo.set_defaults(func=cmd_demo)

    check = sub.add_parser("check", help="run all checks once and send alerts (exit 1 on FAIL)")
    check.add_argument("--db", required=True)
    check.add_argument("--config", default=str(DEFAULT_CONFIG))
    check.add_argument("--webhook", help="webhook URL (or set PIPEOBS_WEBHOOK_URL)")
    check.add_argument("--now", help="evaluate as of this ISO timestamp (default: now, UTC)")
    check.set_defaults(func=cmd_check)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
