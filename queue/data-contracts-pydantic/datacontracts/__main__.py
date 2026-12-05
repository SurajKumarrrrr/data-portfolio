"""Command-line interface: ``python -m datacontracts <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from datacontracts.compatibility import compare_schemas
from datacontracts.contracts import REGISTRY
from datacontracts.governance import check_registry
from datacontracts.pipeline import run

DEFAULT_SCHEMA_DIR = Path("schemas")


def _cmd_export(args: argparse.Namespace) -> int:
    written = REGISTRY.export_snapshots(args.schema_dir, overwrite=args.overwrite)
    for path in written:
        print(f"wrote {path}")
    if not written:
        print("all versions already published")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    result = check_registry(REGISTRY, args.schema_dir)
    for report in result.reports:
        print(
            f"{report.old_version} -> {report.new_version}: {report.level:<8} "
            f"(requires {report.required_bump} bump, {len(report.changes)} changes)"
        )
    for warning in result.warnings:
        print(f"WARN  {warning}")
    for error in result.errors:
        print(f"ERROR {error}")
    print("contract check passed" if result.ok else "contract check FAILED")
    return 0 if result.ok else 1


def _cmd_compat(args: argparse.Namespace) -> int:
    report = compare_schemas(
        REGISTRY.get(args.name, args.old).json_schema(),
        REGISTRY.get(args.name, args.new).json_schema(),
    )
    print(json.dumps(report.to_dict(), indent=2))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    result = run(args.n, args.seed, args.defect_rate, args.out)
    print(json.dumps(result, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="datacontracts", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("export", help="write JSON Schema snapshots for new versions")
    p.add_argument("--schema-dir", type=Path, default=DEFAULT_SCHEMA_DIR)
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=_cmd_export)

    p = sub.add_parser("check", help="CI gate: immutability + semver vs compatibility")
    p.add_argument("--schema-dir", type=Path, default=DEFAULT_SCHEMA_DIR)
    p.set_defaults(func=_cmd_check)

    p = sub.add_parser("compat", help="compatibility report between two versions")
    p.add_argument("name")
    p.add_argument("old")
    p.add_argument("new")
    p.set_defaults(func=_cmd_compat)

    p = sub.add_parser("run", help="end-to-end producer/consumer demo")
    p.add_argument("--n", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--defect-rate", type=float, default=0.05)
    p.add_argument("--out", type=Path, default=Path("output"))
    p.set_defaults(func=_cmd_run)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
