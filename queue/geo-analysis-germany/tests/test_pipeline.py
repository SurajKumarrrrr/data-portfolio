import json

import pandas as pd

from geoanalysis.pipeline import run
from geoanalysis.synthetic import SyntheticConfig


def test_pipeline_end_to_end(tmp_path):
    cfg = SyntheticConfig(n_districts=60, seed=5, total_population=5_000_000)
    summary = run("synthetic", tmp_path, permutations=49, cfg=cfg, make_maps=True)
    assert summary["districts"] == 60
    assert summary["population"] == pd.read_csv(tmp_path / "district_indicators.csv")["population"].sum()
    for f in [
        "summary.json",
        "most_underserved.csv",
        "by_density_class.csv",
        "by_region.csv",
        "district_indicators.gpkg",
        "maps/gap_index.png",
        "maps/lisa_clusters.png",
        "input/districts.gpkg",
        "input/services.gpkg",
    ]:
        assert (tmp_path / f).exists(), f
    saved = json.loads((tmp_path / "summary.json").read_text())
    assert "validation_gap_flag" in saved
    assert 0 <= saved["share_pop_far_from_hospital"] <= 1


def test_pipeline_runs_on_a_directory_source(tmp_path):
    cfg = SyntheticConfig(n_districts=40, seed=9, total_population=3_000_000)
    run("synthetic", tmp_path / "a", permutations=19, cfg=cfg, make_maps=False)
    summary = run(str(tmp_path / "a" / "input"), tmp_path / "b", permutations=19, make_maps=False)
    assert summary["districts"] == 40
