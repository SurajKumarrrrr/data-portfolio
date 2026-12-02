import json

from gtfs_transit.__main__ import main
from gtfs_transit.pipeline import RunConfig, run


def test_end_to_end_on_synthetic_feed(tmp_path):
    cfg = RunConfig(feed=tmp_path / "feed", out_dir=tmp_path / "reports")
    summary = run(cfg)
    assert summary["validation"]["errors"] == 0
    assert summary["trips_total"] > summary["trips_total_compare"] > 0
    assert 0 < summary["coverage_all"]["headway_le_10min"] <= summary["coverage_all"][
        "any_service"] <= 1
    assert summary["travel_min_to"]["Offenbach Marktplatz"] < summary["travel_min_to"][
        "Hanau Hbf"]
    for name in ("coverage_map", "travel_time_map", "departures_by_hour"):
        assert (cfg.out_dir / "figures" / f"{name}.png").stat().st_size > 10_000
    assert json.loads((cfg.out_dir / "summary.json").read_text())["origin"] == "Frankfurt Hbf"


def test_cli_validate(mini_dir, capsys):
    assert main(["validate", str(mini_dir)]) == 0
    assert "unused_stops" in capsys.readouterr().out
