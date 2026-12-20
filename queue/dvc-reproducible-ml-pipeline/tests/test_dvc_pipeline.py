"""Tests for the pipeline *definition* (dvc.yaml) and, if DVC is installed, its caching."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from dvcml.run_all import load_stages, stage_order

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def stages():
    return load_stages(ROOT / "dvc.yaml")


def test_stage_order_follows_data_dependencies(stages):
    assert stage_order(stages) == ["generate", "prepare", "train", "evaluate"]


def test_declared_params_exist_in_params_yaml(stages):
    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    for name, stage in stages.items():
        for key in stage.get("params", []):
            node = params
            for part in key.split("."):
                assert part in node, f"stage {name}: param {key!r} missing in params.yaml"
                node = node[part]


def test_code_deps_exist_and_each_stage_depends_on_its_module(stages):
    for name, stage in stages.items():
        module = re.search(r"-m dvcml\.(\w+)", stage["cmd"]).group(1)
        assert f"src/dvcml/{module}.py" in stage["deps"], f"{name} must depend on its code"
        for dep in stage["deps"]:
            if dep.startswith("src/"):
                assert (ROOT / dep).exists(), dep


OUTPUT_FLAGS = {
    "generate": ["--out"],
    "prepare": ["--out-dir", "--report"],
    "train": ["--model"],
    "evaluate": ["--metrics", "--plots-dir"],
}


def test_cli_paths_match_declared_outs(stages):
    """Every path a stage writes must be declared, otherwise DVC won't track or cache it."""
    assert set(stages) == set(OUTPUT_FLAGS)
    for name, flags in OUTPUT_FLAGS.items():
        stage = stages[name]
        declared = [next(iter(o)) if isinstance(o, dict) else o
                    for key in ("outs", "metrics", "plots") for o in stage.get(key, [])]
        for flag in flags:
            path = re.search(rf"{flag} (\S+)", stage["cmd"]).group(1)
            # either declared exactly, or the flag names a directory holding declared files
            assert any(d.startswith(path) for d in declared), f"{name}: {path} undeclared"


DVC = shutil.which("dvc")


def _dvc(cwd: Path, *args: str) -> str:
    res = subprocess.run(["dvc", *args], cwd=cwd, capture_output=True, text=True, check=True)
    return res.stdout + res.stderr


@pytest.mark.skipif(DVC is None, reason="dvc CLI not installed")
def test_dvc_repro_caches_and_reruns_only_affected_stages(tmp_path):
    work = tmp_path / "proj"
    work.mkdir()
    for item in ("src", "dvc.yaml"):
        src = ROOT / item
        dst = work / item
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy(src, dst)
    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    params["generate"]["n_rows"] = 1500
    params["train"]["hist_gb"]["max_iter"] = 50
    (work / "params.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")
    _dvc(work, "init", "--no-scm", "-q")

    first = _dvc(work, "repro")
    assert (work / "reports" / "metrics.json").exists()
    assert (work / "dvc.lock").exists()
    for stage in ("generate", "prepare", "train", "evaluate"):
        assert f"Running stage '{stage}'" in first

    second = _dvc(work, "repro")
    assert "Running stage" not in second  # everything up to date

    params["train"]["model"] = "ridge"
    (work / "params.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")
    assert "train" in _dvc(work, "status")
    third = _dvc(work, "repro")
    assert "Running stage 'train'" in third
    assert "Running stage 'evaluate'" in third
    assert "Running stage 'generate'" not in third
    assert "Running stage 'prepare'" not in third
