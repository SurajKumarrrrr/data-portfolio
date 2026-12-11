"""District indicators: service supply per capita, accessibility and a composite gap index."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

from geoanalysis.io import METRIC_CRS, SERVICE_TYPES
from geoanalysis.synthetic import sample_points_in_polygon

# Density classes loosely following the EU DEGURBA idea (inhabitants per km²).
DENSITY_BINS = [0, 150, 500, np.inf]
DENSITY_LABELS = ["rural", "intermediate", "urban"]


def count_services(districts: gpd.GeoDataFrame, services: gpd.GeoDataFrame) -> pd.DataFrame:
    """Point-in-polygon join: number of services of each type per district (0 if none)."""
    joined = gpd.sjoin(services, districts[["ags", "geometry"]], how="inner", predicate="within")
    counts = joined.groupby(["ags", "service_type"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=districts["ags"], columns=list(SERVICE_TYPES), fill_value=0)
    counts.columns = [f"n_{c}" for c in counts.columns]
    return counts.reset_index()


def add_supply_indicators(districts: gpd.GeoDataFrame, services: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Area, density, density class and services per 100k residents."""
    out = districts.merge(count_services(districts, services), on="ags", how="left")
    out["area_km2"] = out.area / 1e6
    out["density"] = out["population"] / out["area_km2"]
    out["density_class"] = pd.cut(out["density"], DENSITY_BINS, labels=DENSITY_LABELS, right=False)
    pop = out["population"].replace(0, np.nan)
    for stype in SERVICE_TYPES:
        out[f"{stype}_per_100k"] = out[f"n_{stype}"] / pop * 1e5
    return out


def residential_points(
    districts: gpd.GeoDataFrame, people_per_point: int = 20_000, min_points: int = 5, seed: int = 7
) -> gpd.GeoDataFrame:
    """Sample points inside each district, each carrying an equal share of its population.

    Uniform sampling is a stand-in for a population grid (e.g. the Zensus 100 m grid); it
    spreads residents evenly, which overstates distances in districts with one dense town.
    """
    rng = np.random.default_rng(seed)
    frames = []
    for ags, pop, poly in zip(districts["ags"], districts["population"], districts.geometry, strict=True):
        k = max(min_points, int(round(pop / people_per_point)))
        pts = sample_points_in_polygon(poly, k, rng)
        frames.append(pd.DataFrame({"ags": ags, "weight": pop / k, "x": pts[:, 0], "y": pts[:, 1]}))
    df = pd.concat(frames, ignore_index=True)
    return gpd.GeoDataFrame(
        df[["ags", "weight"]], geometry=gpd.points_from_xy(df["x"], df["y"]), crs=METRIC_CRS
    )


def accessibility(
    residents: gpd.GeoDataFrame,
    services: gpd.GeoDataFrame,
    service_type: str,
    threshold_km: float,
) -> pd.DataFrame:
    """Population-weighted straight-line distance to the nearest service of one type.

    Uses ``sjoin_nearest`` (STRtree under the hood), so the nearest facility may lie in a
    neighbouring district — people cross district borders to reach a hospital.
    """
    targets = services.loc[services["service_type"] == service_type, ["geometry"]]
    if targets.empty:
        raise ValueError(f"no services of type {service_type!r}")
    nearest = gpd.sjoin_nearest(residents, targets, how="left", distance_col="dist_m")
    # Ties return duplicate rows; keep one per resident point.
    nearest = nearest[~nearest.index.duplicated(keep="first")]
    nearest["dist_km"] = nearest["dist_m"] / 1000
    nearest["far"] = nearest["dist_km"] > threshold_km

    def _agg(g: pd.DataFrame) -> pd.Series:
        w = g["weight"]
        return pd.Series(
            {
                f"{service_type}_dist_km": np.average(g["dist_km"], weights=w),
                f"{service_type}_share_far": np.average(g["far"], weights=w),
            }
        )

    return nearest.groupby("ags")[["weight", "dist_km", "far"]].apply(_agg).reset_index()


def zscore(s: pd.Series) -> pd.Series:
    std = s.std(ddof=0)
    return (s - s.mean()) / std if std > 0 else s * 0.0


def gap_index(df: pd.DataFrame, components: dict[str, int]) -> pd.Series:
    """Mean of signed z-scores. ``components`` maps column -> +1 (more is better) or -1.

    Negative values = worse supplied than the average district. Equal weights keep the index
    explainable; the components and signs are explicit so they can be challenged.
    """
    parts = [sign * zscore(df[col].fillna(df[col].median())) for col, sign in components.items()]
    return pd.concat(parts, axis=1).mean(axis=1)


def flag_underserved(gap: pd.Series, quantile: float = 0.1) -> pd.Series:
    """Bottom ``quantile`` of the gap index."""
    return gap <= gap.quantile(quantile)


def summarise_by(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Population-weighted supply and accessibility per group (density class, region, ...)."""
    rows = []
    for key, g in df.groupby(by, observed=True):
        pop = g["population"].sum()
        row = {by: key, "districts": len(g), "population_m": pop / 1e6}
        for stype in SERVICE_TYPES:
            row[f"{stype}_per_100k"] = g[f"n_{stype}"].sum() / pop * 1e5
        for col in [c for c in g.columns if c.endswith("_dist_km") or c.endswith("_share_far")]:
            row[col] = np.average(g[col], weights=g["population"])
        rows.append(row)
    return pd.DataFrame(rows)


def score_against_truth(flagged: pd.Series, truth: pd.Series) -> dict[str, float]:
    """Precision/recall of flagged districts against a planted ground truth."""
    flagged, truth = flagged.astype(bool), truth.astype(bool)
    tp = int((flagged & truth).sum())
    precision = tp / flagged.sum() if flagged.sum() else 0.0
    recall = tp / truth.sum() if truth.sum() else 0.0
    return {
        "flagged": int(flagged.sum()),
        "planted": int(truth.sum()),
        "true_positives": tp,
        "precision": round(float(precision), 3),
        "recall": round(float(recall), 3),
    }
