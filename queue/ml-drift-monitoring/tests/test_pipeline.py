import json

import pandas as pd
import pytest

from driftwatch.cli import main
from driftwatch.data import FEATURES, Scenario, generate_batch, generate_dataset
from driftwatch.pipeline import false_alarm_study, run_simulation, write_outputs


@pytest.fixture(scope="module")
def drift_run():
    return run_simulation(seed=42)


def test_data_is_deterministic():
    a = generate_batch(500, 3, seed=7)
    b = generate_batch(500, 3, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(generate_batch(500, 3, seed=8))


def test_scenario_changes_channel_mix():
    ref, batches = generate_dataset(n_reference=5_000, n_per_week=5_000, weeks=12, seed=1)
    assert (ref["channel"] == "partner").mean() < 0.08
    assert (batches[7]["channel"] == "partner").mean() > 0.25  # week 8
    assert "comparison_portal" in set(batches[10]["channel"])  # week 11
    assert "comparison_portal" not in set(ref["channel"])


def test_stable_scenario_has_no_injected_drift():
    _, batches = generate_dataset(n_reference=1_000, n_per_week=2_000, weeks=12, seed=1,
                                  scenario=Scenario.stable())
    assert (batches[-1]["channel"] == "partner").mean() < 0.08


def test_simulation_detects_scripted_drift(drift_run):
    s = drift_run.summary()
    assert s["baseline_auc"] > 0.72
    # injected shifts are caught in the week they start (sudden) or shortly after (gradual)
    assert s["first_feature_alert"]["channel"] == 8
    assert s["first_feature_alert"]["credit_utilization"] == 10
    assert 5 < s["first_feature_warn"]["income"] <= 12
    # negative controls never fire
    for stable in ("age", "num_late_payments", "employment_type"):
        assert s["first_feature_warn"][stable] is None
    # no false alarms before any drift started
    assert all(w >= 8 for w in s["alert_weeks"])
    # labels arrive 4 weeks late: concept drift of week 8 is only visible in week 12
    assert s["first_performance_flag_report_week"] == 12


def test_weeks_before_drift_are_clean(drift_run):
    for r in drift_run.reports[:4]:
        assert r.severity == "ok", r.flagged()


def test_false_alarm_study_small():
    rates = false_alarm_study(n_seeds=2, weeks=4)
    assert rates["stable_weeks"] == 8
    assert rates["driftwatch"] <= rates["p_value_only"]
    assert rates["driftwatch"] == 0.0


def test_write_outputs(drift_run, tmp_path):
    report = write_outputs(drift_run, tmp_path)
    text = report.read_text()
    assert "PSI per check and batch" in text and "🔴" in text
    assert len(list((tmp_path / "batches").glob("*.json"))) == 12
    alerts = [json.loads(line) for line in (tmp_path / "alerts.jsonl").read_text().splitlines()]
    assert {a["check"] for a in alerts} >= {"channel", "credit_utilization", "performance"}
    assert json.loads((tmp_path / "summary.json").read_text())["weeks"] == 12


def test_cli_demo_gate(tmp_path, capsys):
    assert main(["demo", "--out", str(tmp_path), "--weeks", "4"]) == 0
    assert main(["demo", "--out", str(tmp_path), "--fail-on", "alert"]) == 1
    assert "report written" in capsys.readouterr().out


def test_cli_check(tmp_path, drift_run, capsys):
    write_outputs(drift_run, tmp_path)
    batch = generate_batch(2_000, 9, seed=42)[FEATURES]
    batch.to_csv(tmp_path / "batch.csv", index=False)
    code = main(["check", "--profile", str(tmp_path / "profile.json"), "--batch", str(tmp_path / "batch.csv"),
                 "--fail-on", "warn"])
    out = capsys.readouterr().out
    assert code == 1
    assert "channel" in out and "overall: alert" in out
