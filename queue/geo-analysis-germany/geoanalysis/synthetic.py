"""Deterministic synthetic Germany: districts, population and public-service locations.

The real inputs (BKG district boundaries, Destatis population, OSM services) need the
internet, so tests and the default run use this generator instead. It is *not* real data:

* District polygons are Voronoi cells clipped to a stylised outline of Germany; seeds are
  denser around 14 large-city anchor points, so urban districts are small, like
  kreisfreie Städte.
* Population follows a rural base density plus Gaussian urban kernels, scaled to ~83 M.
* Services are drawn per district from Poisson rates close to German orders of magnitude
  (e.g. ~2.3 hospitals per 100k residents), multiplied by a *planted* provision factor.
  A few spatially smooth "cold spots" lower that factor, and the districts inside them are
  flagged ``planted_underserved`` so the analysis can be scored against a known truth.
"""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import MultiPoint, Polygon

from geoanalysis.io import METRIC_CRS

# Stylised outline of Germany (lon, lat). Coarse on purpose; good enough for a synthetic map.
GERMANY_OUTLINE_WGS84: list[tuple[float, float]] = [
    (8.6, 54.9),
    (9.9, 54.8),
    (11.0, 54.4),
    (12.3, 54.4),
    (13.8, 54.2),
    (14.2, 53.9),
    (14.4, 53.3),
    (14.1, 52.8),
    (14.7, 52.1),
    (14.9, 51.4),
    (15.0, 51.0),
    (14.3, 50.9),
    (12.9, 50.4),
    (12.1, 50.3),
    (12.5, 49.8),
    (13.8, 48.8),
    (13.4, 48.3),
    (13.0, 47.5),
    (12.2, 47.7),
    (10.5, 47.5),
    (9.6, 47.5),
    (8.6, 47.7),
    (7.6, 47.6),
    (7.5, 48.3),
    (8.2, 49.0),
    (6.4, 49.2),
    (6.4, 49.6),
    (6.1, 50.1),
    (6.0, 50.8),
    (6.1, 51.2),
    (5.9, 51.8),
    (6.8, 51.9),
    (7.0, 52.4),
    (7.2, 53.3),
    (8.3, 53.6),
    (8.9, 54.0),
]

# (name, lon, lat, peak density per km², kernel sigma in km) — anchors only, not real figures.
CITY_ANCHORS: list[tuple[str, float, float, float, float]] = [
    ("Berlin", 13.40, 52.52, 4000, 14),
    ("Hamburg", 10.00, 53.55, 3000, 11),
    ("München", 11.58, 48.14, 3500, 10),
    ("Köln", 6.96, 50.94, 3000, 9),
    ("Frankfurt", 8.68, 50.11, 2800, 9),
    ("Stuttgart", 9.18, 48.78, 2500, 9),
    ("Düsseldorf", 6.78, 51.23, 2800, 8),
    ("Dortmund", 7.47, 51.51, 2200, 12),
    ("Leipzig", 12.37, 51.34, 1800, 8),
    ("Dresden", 13.74, 51.05, 1600, 8),
    ("Hannover", 9.73, 52.37, 2200, 8),
    ("Nürnberg", 11.08, 49.45, 2300, 8),
    ("Bremen", 8.80, 53.08, 1800, 7),
    ("Essen", 7.01, 51.46, 2500, 10),
]

# Expected services per 100k residents before the provision factor is applied.
BASE_RATES_PER_100K: dict[str, float] = {
    "hospital": 2.3,
    "pharmacy": 21.0,
    "school": 38.0,
    "train_station": 6.5,
}

# Centres of planted under-provision (lon, lat, strength, radius km). Negative = fewer services.
COLD_SPOTS: list[tuple[float, float, float, float]] = [
    (13.2, 53.3, -0.9, 70),  # rural north-east
    (12.4, 50.6, -0.7, 50),  # border region in the east
    (8.0, 49.8, -0.6, 45),  # a pocket in the south-west
    (10.6, 52.9, -0.6, 55),  # heathland in the north
]


@dataclass(frozen=True)
class SyntheticConfig:
    n_districts: int = 400
    seed: int = 42
    total_population: int = 83_200_000
    rural_density: float = 90.0
    urban_seed_share: float = 0.55
    underserved_threshold: float = 0.6


def germany_outline(crs: str = METRIC_CRS) -> Polygon:
    """Stylised outline polygon of Germany in the requested CRS."""
    gs = gpd.GeoSeries([Polygon(GERMANY_OUTLINE_WGS84)], crs="EPSG:4326").to_crs(crs)
    return gs.iloc[0]


def _project_lonlat(lons: list[float], lats: list[float]) -> np.ndarray:
    pts = gpd.GeoSeries(gpd.points_from_xy(lons, lats), crs="EPSG:4326").to_crs(METRIC_CRS)
    return np.column_stack([pts.x.to_numpy(), pts.y.to_numpy()])


def sample_points_in_polygon(poly: Polygon, n: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform rejection sampling of ``n`` points inside ``poly``; returns an (n, 2) array."""
    if n == 0:
        return np.empty((0, 2))
    minx, miny, maxx, maxy = poly.bounds
    shapely.prepare(poly)
    out: list[np.ndarray] = []
    have = 0
    while have < n:
        batch = max(64, 2 * (n - have))
        xs = rng.uniform(minx, maxx, batch)
        ys = rng.uniform(miny, maxy, batch)
        inside = shapely.contains_xy(poly, xs, ys)
        pts = np.column_stack([xs[inside], ys[inside]])
        out.append(pts)
        have += len(pts)
    return np.vstack(out)[:n]


def _sample_near_center(poly: Polygon, n: int, rng: np.random.Generator) -> np.ndarray:
    """Points clustered around the district's representative point (services sit in towns)."""
    if n == 0:
        return np.empty((0, 2))
    c = poly.representative_point()
    sigma = np.sqrt(poly.area) / 4
    shapely.prepare(poly)
    xs = rng.normal(c.x, sigma, 4 * n)
    ys = rng.normal(c.y, sigma, 4 * n)
    inside = shapely.contains_xy(poly, xs, ys)
    pts = np.column_stack([xs[inside], ys[inside]])[:n]
    if len(pts) < n:
        pts = np.vstack([pts, sample_points_in_polygon(poly, n - len(pts), rng)])
    return pts


def make_districts(cfg: SyntheticConfig) -> gpd.GeoDataFrame:
    """Voronoi districts with population, macro-region and a planted provision factor."""
    rng = np.random.default_rng(cfg.seed)
    outline = germany_outline()
    cities = _project_lonlat([c[1] for c in CITY_ANCHORS], [c[2] for c in CITY_ANCHORS])
    peaks = np.array([c[3] for c in CITY_ANCHORS])
    sigmas_m = np.array([c[4] for c in CITY_ANCHORS]) * 1000

    n_urban = int(cfg.n_districts * cfg.urban_seed_share)
    idx = rng.choice(len(cities), n_urban, p=peaks / peaks.sum())
    urban = cities[idx] + rng.normal(0, 1, (n_urban, 2)) * (sigmas_m[idx, None] * 2.2)
    urban = urban[shapely.contains_xy(outline, urban[:, 0], urban[:, 1])]
    uniform = sample_points_in_polygon(outline, cfg.n_districts - len(urban), rng)
    seeds = np.vstack([urban, uniform])

    cells = shapely.voronoi_polygons(MultiPoint(seeds), extend_to=outline.buffer(200_000))
    polys = [g.intersection(outline) for g in cells.geoms]
    polys = [p for p in polys if not p.is_empty and p.area > 0]
    gdf = gpd.GeoDataFrame(geometry=polys, crs=METRIC_CRS)

    cent = gdf.geometry.representative_point()
    xy = np.column_stack([cent.x.to_numpy(), cent.y.to_numpy()])
    d2 = ((xy[:, None, :] - cities[None, :, :]) ** 2).sum(axis=2)
    density = cfg.rural_density + (peaks[None, :] * np.exp(-d2 / (2 * sigmas_m[None, :] ** 2))).sum(axis=1)
    raw = density * gdf.area.to_numpy() / 1e6 * rng.lognormal(0, 0.15, len(gdf))
    pop = np.round(raw / raw.sum() * cfg.total_population).astype("int64")

    spots = _project_lonlat([s[0] for s in COLD_SPOTS], [s[1] for s in COLD_SPOTS])
    strength = np.array([s[2] for s in COLD_SPOTS])
    radius = np.array([s[3] for s in COLD_SPOTS]) * 1000
    ds2 = ((xy[:, None, :] - spots[None, :, :]) ** 2).sum(axis=2)
    field = (strength[None, :] * np.exp(-ds2 / (2 * radius[None, :] ** 2))).sum(axis=1)
    provision = np.exp(field + rng.normal(0, 0.12, len(gdf)))

    # Sort west->east, north->south so keys look stable and human-readable.
    order = np.lexsort((-xy[:, 1].round(-4), xy[:, 0].round(-4)))
    gdf = gdf.iloc[order].reset_index(drop=True)
    xy, pop, provision = xy[order], pop[order], provision[order]

    gdf["ags"] = [f"SYN{i:04d}" for i in range(len(gdf))]
    gdf["name"] = [f"Synthetic district {i:03d}" for i in range(len(gdf))]
    gdf["state"] = _macro_region(xy, outline)
    gdf["population"] = pop
    gdf["provision_factor"] = provision.round(3)
    gdf["planted_underserved"] = provision < cfg.underserved_threshold
    return gdf[["ags", "name", "state", "population", "provision_factor", "planted_underserved", "geometry"]]


def _macro_region(xy: np.ndarray, outline: Polygon) -> list[str]:
    """Five synthetic macro-regions from position in the bounding box (no real state borders)."""
    minx, miny, maxx, maxy = outline.bounds
    fx = (xy[:, 0] - minx) / (maxx - minx)
    fy = (xy[:, 1] - miny) / (maxy - miny)
    labels = []
    for x, y in zip(fx, fy, strict=True):
        if 0.35 <= x <= 0.65 and 0.35 <= y <= 0.65:
            labels.append("Centre")
        elif y > 0.65 and y - 0.65 >= abs(x - 0.5) - 0.15:
            labels.append("North")
        elif y < 0.35 and 0.35 - y >= abs(x - 0.5) - 0.15:
            labels.append("South")
        else:
            labels.append("East" if x > 0.5 else "West")
    return labels


def make_services(districts: gpd.GeoDataFrame, seed: int = 42) -> gpd.GeoDataFrame:
    """Poisson service counts per district, placed around district centres."""
    rng = np.random.default_rng(seed + 1)
    density = districts["population"] / (districts.area / 1e6)
    # Hospitals concentrate in cities; stations scale partly with area (rail lines cross land).
    urban_bias = np.clip(np.log10(density.clip(lower=10)) - 1.3, 0.5, 2.0)
    frames = []
    for stype, rate in BASE_RATES_PER_100K.items():
        lam = districts["population"] / 1e5 * rate * districts["provision_factor"]
        if stype == "hospital":
            lam = lam * urban_bias / urban_bias.mean()
        if stype == "train_station":
            lam = 0.5 * lam + 0.5 * (districts.area / districts.area.sum()) * lam.sum()
        counts = rng.poisson(lam.to_numpy())
        for poly, k in zip(districts.geometry, counts, strict=True):
            sampler = sample_points_in_polygon if stype == "train_station" else _sample_near_center
            pts = sampler(poly, int(k), rng)
            if len(pts):
                frames.append(pd.DataFrame({"service_type": stype, "x": pts[:, 0], "y": pts[:, 1]}))
    df = pd.concat(frames, ignore_index=True)
    return gpd.GeoDataFrame(
        df[["service_type"]], geometry=gpd.points_from_xy(df["x"], df["y"]), crs=METRIC_CRS
    )


def generate(cfg: SyntheticConfig | None = None) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Return (districts, services) for the given config."""
    cfg = cfg or SyntheticConfig()
    districts = make_districts(cfg)
    services = make_services(districts, seed=cfg.seed)
    return districts, services
