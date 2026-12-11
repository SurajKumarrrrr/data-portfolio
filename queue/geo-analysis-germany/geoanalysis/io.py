"""Input contract, CRS handling and persistence.

Every data source (synthetic generator or real download) must produce two layers:

* districts: ``ags`` (district key, str), ``name``, ``state``, ``population`` (int), polygon geometry
* services:  ``service_type`` (one of :data:`SERVICE_TYPES`), point geometry

All analysis runs in ETRS89 / UTM zone 32N (EPSG:25832), the metric CRS used by German
federal and state agencies, so areas are in m² and distances in metres.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd

METRIC_CRS = "EPSG:25832"
SERVICE_TYPES: tuple[str, ...] = ("hospital", "pharmacy", "school", "train_station")
DISTRICT_COLUMNS = ("ags", "name", "state", "population")


class SchemaError(ValueError):
    """Raised when an input layer violates the data contract."""


def validate_districts(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Check the district layer and return it in the metric CRS."""
    missing = [c for c in DISTRICT_COLUMNS if c not in gdf.columns]
    if missing:
        raise SchemaError(f"districts missing columns: {missing}")
    if gdf.crs is None:
        raise SchemaError("districts layer has no CRS")
    if gdf.empty:
        raise SchemaError("districts layer is empty")
    if gdf["ags"].duplicated().any():
        dupes = gdf.loc[gdf["ags"].duplicated(), "ags"].tolist()[:5]
        raise SchemaError(f"duplicate district keys (ags): {dupes}")
    if (gdf["population"] < 0).any() or gdf["population"].isna().any():
        raise SchemaError("population must be non-negative and not null")
    geom_types = set(gdf.geom_type.unique())
    if not geom_types <= {"Polygon", "MultiPolygon"}:
        raise SchemaError(f"districts must be polygons, got {sorted(geom_types)}")
    out = gdf.to_crs(METRIC_CRS).copy()
    out["ags"] = out["ags"].astype(str)
    out["population"] = out["population"].astype("int64")
    out["geometry"] = out.geometry.make_valid()
    return out.reset_index(drop=True)


def validate_services(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Check the service layer and return it in the metric CRS."""
    if "service_type" not in gdf.columns:
        raise SchemaError("services missing column: service_type")
    if gdf.crs is None:
        raise SchemaError("services layer has no CRS")
    unknown = set(gdf["service_type"].unique()) - set(SERVICE_TYPES)
    if unknown:
        raise SchemaError(f"unknown service types: {sorted(unknown)}")
    if not set(gdf.geom_type.unique()) <= {"Point"}:
        raise SchemaError("services must be points")
    return gdf.to_crs(METRIC_CRS).reset_index(drop=True)


def load_layers(source_dir: Path) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Load ``districts.gpkg`` and ``services.gpkg`` from a directory."""
    districts = gpd.read_file(source_dir / "districts.gpkg")
    services = gpd.read_file(source_dir / "services.gpkg")
    return validate_districts(districts), validate_services(services)


def save_layers(districts: gpd.GeoDataFrame, services: gpd.GeoDataFrame, out_dir: Path) -> None:
    """Persist both layers as GeoPackages (the open OGC format, unlike shapefiles no 10-char names)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    districts.to_file(out_dir / "districts.gpkg", driver="GPKG")
    services.to_file(out_dir / "services.gpkg", driver="GPKG")


def to_plain_frame(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    """Drop geometry for CSV export."""
    return pd.DataFrame(gdf.drop(columns=gdf.geometry.name))
