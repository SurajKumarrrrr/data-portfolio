import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

from geoanalysis.io import METRIC_CRS
from geoanalysis.metrics import (
    accessibility,
    add_supply_indicators,
    count_services,
    flag_underserved,
    gap_index,
    residential_points,
    score_against_truth,
    summarise_by,
)


def test_count_services_point_in_polygon(grid3, toy_services):
    counts = count_services(grid3, toy_services).set_index("ags")
    assert counts.loc["G00", "n_hospital"] == 2
    assert counts.loc["G04", "n_pharmacy"] == 1
    assert counts.loc["G08", "n_school"] == 1
    assert counts["n_train_station"].sum() == 0
    assert len(counts) == 9  # districts without services are kept with zeros


def test_supply_indicators(grid3, toy_services):
    ind = add_supply_indicators(grid3, toy_services).set_index("ags")
    assert ind.loc["G00", "area_km2"] == pytest.approx(100.0)
    assert ind.loc["G00", "density"] == pytest.approx(1000.0)
    assert ind.loc["G00", "density_class"] == "urban"
    assert ind.loc["G00", "hospital_per_100k"] == pytest.approx(2.0)


def test_residential_points_preserve_population(grid3):
    res = residential_points(grid3, people_per_point=10_000)
    assert res.groupby("ags")["weight"].sum().to_dict() == pytest.approx(dict.fromkeys(grid3["ags"], 100_000))
    assert (res.groupby("ags").size() == 10).all()


def test_accessibility_distance_is_exact_for_known_points():
    residents = gpd.GeoDataFrame(
        {"ags": ["A", "A", "B"], "weight": [1.0, 3.0, 1.0]},
        geometry=[Point(0, 0), Point(0, 4_000), Point(30_000, 0)],
        crs=METRIC_CRS,
    )
    services = gpd.GeoDataFrame({"service_type": ["hospital"]}, geometry=[Point(0, 0)], crs=METRIC_CRS)
    acc = accessibility(residents, services, "hospital", threshold_km=20).set_index("ags")
    assert acc.loc["A", "hospital_dist_km"] == pytest.approx((0 * 1 + 4 * 3) / 4)
    assert acc.loc["A", "hospital_share_far"] == 0
    assert acc.loc["B", "hospital_dist_km"] == pytest.approx(30)
    assert acc.loc["B", "hospital_share_far"] == 1


def test_accessibility_requires_targets(toy_services):
    res = gpd.GeoDataFrame({"ags": ["A"], "weight": [1.0]}, geometry=[Point(0, 0)], crs=METRIC_CRS)
    with pytest.raises(ValueError, match="no services"):
        accessibility(res, toy_services, "train_station", 5)


def test_gap_index_signs_and_flag():
    df = pd.DataFrame({"supply": [1.0, 2.0, 3.0, 4.0], "dist": [40.0, 30.0, 20.0, 10.0]})
    g = gap_index(df, {"supply": 1, "dist": -1})
    assert g.is_monotonic_increasing
    assert g.mean() == pytest.approx(0.0)
    assert flag_underserved(g, quantile=0.25).tolist() == [True, False, False, False]


def test_gap_index_constant_column_does_not_blow_up():
    df = pd.DataFrame({"a": [1.0, 1.0, 1.0], "b": [1.0, 2.0, 3.0]})
    assert np.isfinite(gap_index(df, {"a": 1, "b": 1})).all()


def test_summarise_by_is_population_weighted():
    df = pd.DataFrame(
        {
            "cls": ["x", "x"],
            "population": [100_000, 300_000],
            "n_hospital": [1, 1],
            "n_pharmacy": [0, 0],
            "n_school": [0, 0],
            "n_train_station": [0, 0],
            "hospital_dist_km": [10.0, 2.0],
        }
    )
    row = summarise_by(df, "cls").iloc[0]
    assert row["hospital_per_100k"] == pytest.approx(0.5)
    assert row["hospital_dist_km"] == pytest.approx(4.0)


def test_score_against_truth():
    s = score_against_truth(pd.Series([True, True, False, False]), pd.Series([True, False, True, False]))
    assert s == {"flagged": 2, "planted": 2, "true_positives": 1, "precision": 0.5, "recall": 0.5}
