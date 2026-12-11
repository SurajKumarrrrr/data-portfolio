import numpy as np
import shapely

from geoanalysis.synthetic import SyntheticConfig, generate, germany_outline, sample_points_in_polygon


def test_generator_is_deterministic():
    cfg = SyntheticConfig(n_districts=60, seed=11)
    d1, s1 = generate(cfg)
    d2, s2 = generate(cfg)
    assert d1["population"].tolist() == d2["population"].tolist()
    assert d1.geometry.equals(d2.geometry)
    assert len(s1) == len(s2)


def test_districts_partition_the_outline(small_synthetic):
    districts, _ = small_synthetic
    outline = germany_outline()
    assert districts.geometry.is_valid.all()
    assert abs(districts.area.sum() - outline.area) / outline.area < 1e-6
    # No overlaps: the union has the same area as the sum of parts.
    assert abs(shapely.union_all(districts.geometry.values).area - districts.area.sum()) < 1e3


def test_population_scaled_to_total(small_synthetic):
    districts, _ = small_synthetic
    assert abs(districts["population"].sum() - 10_000_000) <= len(districts)
    assert (districts["population"] > 0).all()
    assert districts["ags"].is_unique


def test_services_fall_inside_outline_and_have_known_types(small_synthetic):
    districts, services = small_synthetic
    outline = germany_outline()
    assert shapely.contains_xy(outline, services.geometry.x, services.geometry.y).all()
    assert set(services["service_type"]) == {"hospital", "pharmacy", "school", "train_station"}


def test_planted_flags_match_provision_factor(small_synthetic):
    districts, _ = small_synthetic
    assert (districts["planted_underserved"] == (districts["provision_factor"] < 0.6)).all()


def test_sample_points_in_polygon_count_and_containment():
    poly = shapely.Polygon([(0, 0), (10, 0), (0, 10)])
    pts = sample_points_in_polygon(poly, 500, np.random.default_rng(0))
    assert pts.shape == (500, 2)
    assert shapely.contains_xy(poly, pts[:, 0], pts[:, 1]).all()
    assert sample_points_in_polygon(poly, 0, np.random.default_rng(0)).shape == (0, 2)
