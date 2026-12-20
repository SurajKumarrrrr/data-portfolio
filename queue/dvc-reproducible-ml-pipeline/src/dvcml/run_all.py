"""Run every stage defined in dvc.yaml in order, without DVC.

Useful for a quick smoke test or environments where DVC isn't installed. It executes the
exact ``cmd`` strings from dvc.yaml (topologically sorted by deps/outs), so there is no
second copy of the pipeline definition to drift out of sync. No caching - that is what
``dvc repro`` is for.
"""

from __future__ import annotations

import argparse
import subprocess
import time
from graphlib import TopologicalSorter
from pathlib import Path
from typing import Any

import yaml


def load_stages(dvc_yaml: str | Path = "dvc.yaml") -> dict[str, dict[str, Any]]:
    with Path(dvc_yaml).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)["stages"]


def _out_paths(stage: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for key in ("outs", "metrics", "plots"):
        for item in stage.get(key, []):
            paths.append(next(iter(item)) if isinstance(item, dict) else item)
    return paths


def stage_order(stages: dict[str, dict[str, Any]]) -> list[str]:
    """Order stages so each runs after the stages producing its deps."""
    producer = {path: name for name, st in stages.items() for path in _out_paths(st)}

    def produced_by(dep: str) -> str | None:
        for path, name in producer.items():
            if dep == path or dep.startswith(path.rstrip("/") + "/"):
                return name
        return None

    graph = {
        name: {p for d in st.get("deps", []) if (p := produced_by(d)) and p != name}
        for name, st in stages.items()
    }
    return list(TopologicalSorter(graph).static_order())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dvc-yaml", default="dvc.yaml")
    args = parser.parse_args()
    stages = load_stages(args.dvc_yaml)
    for name in stage_order(stages):
        t0 = time.perf_counter()
        subprocess.run(stages[name]["cmd"], shell=True, check=True)
        print(f"[run_all] {name} finished in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
