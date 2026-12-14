import json
from datetime import timedelta
from pathlib import Path

import pytest

from pipeobs.cli import DEFAULT_CONFIG, main
from pipeobs.config import load_config
from pipeobs.evaluate import replay, score_incidents, volume_ablation
from pipeobs.simulate import INCIDENT_KINDS, PROFILES, simulate
from pipeobs.store import MetadataStore


@pytest.fixture(scope="module")
def simulated():
    store = MetadataStore()
    sim = simulate(store, days=60, seed=7, warmup_days=35, incidents_per_kind=1)
    return store, sim, load_config(DEFAULT_CONFIG)


def test_simulation_is_deterministic():
    a, b = MetadataStore(), MetadataStore()
    sim_a = simulate(a, days=60, seed=1, incidents_per_kind=1)
    sim_b = simulate(b, days=60, seed=1, incidents_per_kind=1)
    assert sim_a.incidents == sim_b.incidents
    end = sim_a.end + timedelta(days=1)
    assert [r.rows_written for r in a.runs("orders_daily", end)] == [
        r.rows_written for r in b.runs("orders_daily", end)
    ]


def test_simulation_labels_every_kind(simulated):
    store, sim, _ = simulated
    assert len(sim.incidents) == len(PROFILES) * len(INCIDENT_KINDS)
    assert all(i.day >= sim.warmup_days for i in sim.incidents)
    assert len(store.runs("orders_daily", sim.end, limit=1000)) == 60


def test_config_schedules_match_simulated_profiles():
    configs = {c.name: c for c in load_config(DEFAULT_CONFIG)}
    for prof in PROFILES:
        assert (configs[prof.name].schedule.hour, configs[prof.name].schedule.minute) == (
            prof.start_hour,
            prof.start_minute,
        )


def test_replay_detects_all_incidents(simulated):
    store, sim, configs = simulated
    log = replay(store, configs, sim.start + timedelta(days=sim.warmup_days), sim.end)
    metrics = score_incidents(log, sim.incidents)
    assert metrics["detected"] == metrics["incidents"]
    assert metrics["alert_precision"] >= 0.9
    assert metrics["notifications_fired"] < metrics["non_ok_check_results"]


def test_volume_ablation_default_beats_unfloored(simulated):
    store, sim, configs = simulated
    abl = volume_ablation(store, configs, sim)
    default, no_floor = list(abl.values())[:2]
    assert default["recall"] == 1.0
    assert default["fp"] < no_floor["fp"]


def test_incident_placement_rejects_impossible_requests():
    import random

    from pipeobs.simulate import _pick_incident_days

    days = _pick_incident_days(random.Random(0), 10, 40, 10, min_gap=3)
    assert len(days) == 10 and all(b - a >= 3 for a, b in zip(days, days[1:], strict=False))
    with pytest.raises(ValueError):
        _pick_incident_days(random.Random(0), 0, 10, 10, min_gap=3)


def test_load_config_rejects_empty(tmp_path):
    path = tmp_path / "empty.toml"
    path.write_text("[other]\nx = 1\n")
    with pytest.raises(ValueError):
        load_config(path)


def test_cli_demo_and_check(tmp_path, capsys):
    db, out = tmp_path / "demo.db", tmp_path / "reports"
    assert main(["demo", "--db", str(db), "--out", str(out), "--days", "70"]) == 0
    metrics = json.loads(Path(out / "metrics.json").read_text())
    assert metrics["incidents"]["incidents"] == 30
    assert "| orders_daily |" in (out / "health_report.md").read_text()

    # Ten days after the history ends every pipeline is stale -> exit code 1.
    code = main(["check", "--db", str(db), "--now", "2026-12-01T00:00:00+00:00"])
    assert code == 1
    assert "fired=" in capsys.readouterr().out
