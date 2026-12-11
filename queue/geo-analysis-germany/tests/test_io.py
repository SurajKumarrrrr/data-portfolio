import geopandas as gpd
import pytest
from shapely.geometry import Point

from geoanalysis.io import (
    METRIC_CRS,
    SchemaError,
    load_layers,
    save_layers,
    validate_districts,
    validate_services,
)


def test_validate_reprojects_from_wgs84(grid3):
    wgs = grid3.copy()
    wgs["geometry"] = gpd.GeoSeries(wgs.geometry, crs=METRIC_CRS).to_crs("EPSG:4326")
    wgs = wgs.set_crs("EPSG:4326", allow_override=True)
    out = validate_districts(wgs)
    assert out.crs.to_string() == METRIC_CRS
    assert abs(out.area.iloc[0] - 1e8) / 1e8 < 1e-3


@pytest.mark.parametrize(
    "mutate, msg",
    [
        (lambda g: g.drop(columns="population"), "missing"),
        (lambda g: g.assign(ags="same"), "duplicate"),
        (lambda g: g.assign(population=-1), "non-negative"),
    ],
)
def test_district_contract_violations(grid3, mutate, msg):
    with pytest.raises(SchemaError, match=msg):
        validate_districts(mutate(grid3))


def test_districts_without_crs_rejected(grid3):
    with pytest.raises(SchemaError, match="CRS"):
        validate_districts(grid3.set_crs(None, allow_override=True))


def test_service_contract(toy_services):
    assert len(validate_services(toy_services)) == 4
    bad = toy_services.assign(service_type="casino")
    with pytest.raises(SchemaError, match="unknown"):
        validate_services(bad)
    lines = gpd.GeoDataFrame({"service_type": ["hospital"]}, geometry=[Point(0, 0).buffer(1)], crs=METRIC_CRS)
    with pytest.raises(SchemaError, match="points"):
        validate_services(lines)


def test_geopackage_roundtrip(tmp_path, grid3, toy_services):
    save_layers(grid3, toy_services, tmp_path)
    d, s = load_layers(tmp_path)
    assert d["ags"].tolist() == grid3["ags"].tolist()
    assert d["population"].sum() == 900_000
    assert len(s) == 4
