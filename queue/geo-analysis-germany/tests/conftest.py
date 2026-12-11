import geopandas as gpd
import pytest
from shapely.geometry import Point, box

from geoanalysis.io import METRIC_CRS
from geoanalysis.synthetic import SyntheticConfig, generate


def grid(n: int, size: float = 10_000.0) -> gpd.GeoDataFrame:
    """n x n grid of square districts (metres), row-major."""
    cells = [box(c * size, r * size, (c + 1) * size, (r + 1) * size) for r in range(n) for c in range(n)]
    return gpd.GeoDataFrame(
        {
            "ags": [f"G{i:02d}" for i in range(n * n)],
            "name": [f"cell {i}" for i in range(n * n)],
            "state": "Test",
            "population": [100_000] * (n * n),
        },
        geometry=cells,
        crs=METRIC_CRS,
    )


@pytest.fixture
def grid3() -> gpd.GeoDataFrame:
    return grid(3)


@pytest.fixture
def toy_services() -> gpd.GeoDataFrame:
    # Two hospitals in cell 0, one pharmacy in cell 4 (centre), one school in cell 8.
    pts = [Point(2_000, 2_000), Point(8_000, 8_000), Point(15_000, 15_000), Point(25_000, 25_000)]
    return gpd.GeoDataFrame(
        {"service_type": ["hospital", "hospital", "pharmacy", "school"]}, geometry=pts, crs=METRIC_CRS
    )


@pytest.fixture(scope="session")
def small_synthetic():
    return generate(SyntheticConfig(n_districts=80, seed=3, total_population=10_000_000))
