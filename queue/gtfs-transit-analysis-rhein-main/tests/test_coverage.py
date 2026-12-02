import numpy as np
import pandas as pd

from gtfs_transit.coverage import accessibility_from_origin, coverage_table, covered_mask
from gtfs_transit.geo import haversine_m, offset_km


def _stops():
    return pd.DataFrame({
        "stop_id": ["bus", "rail"],
        "stop_lat": [50.10, 50.20],
        "stop_lon": [8.60, 8.60],
        "has_rail": [False, True],
        "daily_departures": [100, 50],
        "best_headway_min": [10.0, 30.0],
    })


def _pop():
    pts = [offset_km(50.10, 8.60, 0.3, 0), offset_km(50.10, 8.60, 0.6, 0),
           offset_km(50.20, 8.60, 0.6, 0), offset_km(50.20, 8.60, 1.0, 0)]
    return pd.DataFrame({"lat": [p[0] for p in pts], "lon": [p[1] for p in pts],
                         "town": ["X", "X", "Y", "Y"], "residents": 100})


def test_offset_km_round_trip():
    lat, lon = offset_km(50.1, 8.6, 0.3, 0.4)
    assert abs(haversine_m(50.1, 8.6, lat, lon) - 500) < 1


def test_mode_specific_catchments():
    # 300 m from bus: yes; 600 m from bus: no; 600 m from rail: yes; 1 km from rail: no
    assert covered_mask(_pop(), _stops()).tolist() == [True, False, True, False]


def test_coverage_table_by_threshold():
    table = coverage_table(_pop(), _stops()).set_index("town")
    assert table.loc["ALL", "any_service"] == 0.5
    assert table.loc["ALL", "headway_le_10min"] == 0.25  # rail stop runs every 30 min
    assert table.loc["Y", "headway_le_30min"] == 0.5
    assert table.loc["ALL", "residents"] == 400


def test_accessibility_adds_walk_time():
    travel = pd.Series({"bus": 10.0, "rail": np.inf})
    door = accessibility_from_origin(_pop(), _stops(), travel)
    assert abs(door[0] - (10 + 300 * 1.3 / 1.2 / 60)) < 0.05
    assert np.isinf(door[2])
