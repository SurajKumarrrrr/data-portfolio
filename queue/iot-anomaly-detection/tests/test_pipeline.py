import json

from iot_anomaly.cli import main
from iot_anomaly.pipeline import run, time_split


def test_time_split_is_chronological(fleet, small_cfg):
    train, test = time_split(fleet[0], small_cfg)
    assert train["timestamp"].max() < test["timestamp"].min()
    assert len(train) + len(test) == len(fleet[0])


def test_run_ensemble_beats_members(small_cfg, tmp_path):
    res = run(small_cfg, tmp_path, plot_machine="M01")
    dets = res["detectors"]
    assert set(dets) == {"rolling_zscore", "isolation_forest", "flatline", "ensemble"}
    ens = dets["ensemble"]["event_recall"]
    assert all(ens >= dets[d]["event_recall"] for d in dets)
    assert ens >= 0.75
    assert dets["flatline"]["recall_by_type"]["stuck"] == 1.0
    assert (tmp_path / "M01_test.png").stat().st_size > 10_000
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert saved["data"]["test_events"] == res["data"]["test_events"]


def test_cli_smoke(tmp_path, capsys):
    rc = main(
        ["--machines", "2", "--days", "9", "--train-days", "4", "--out", str(tmp_path),
         "--export-data", str(tmp_path / "data")]
    )
    assert rc == 0
    assert "Event recall" in capsys.readouterr().out
    assert (tmp_path / "comparison.md").exists()
    assert (tmp_path / "data" / "readings.csv").exists()
