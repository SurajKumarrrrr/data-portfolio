# geo-analysis-germany

Where do residents have fewer hospitals, pharmacies, schools and stations than their neighbours? A GeoPandas pipeline that joins service locations to districts, measures accessibility, and tests whether the gaps cluster in space.

[![ci](https://github.com/SurajKumarrrrr/geo-analysis-germany/actions/workflows/ci.yml/badge.svg)](https://github.com/SurajKumarrrrr/geo-analysis-germany/actions/workflows/ci.yml)

> **Data note:** the default run and all tests use a **deterministic synthetic Germany**
> (Voronoi districts in a stylised outline, generated population and service points). None of
> the numbers below describe real German districts. `scripts/download_data.py` fetches the real
> inputs (BKG VG250-EW boundaries + population, OpenStreetMap services), and the same pipeline
> runs on them. That path needs the internet, so it is not run in CI and no results from it are
> shown here.

## Problem

Planning questions like "which districts are underserved with hospitals?" are spatial questions. A simple per-capita table misses two things:

1. **Borders do not stop people.** A district with no hospital may sit 5 km from one across the border. Distance to the nearest facility matters as well as the count inside the district.
2. **Gaps cluster.** If underserved districts sit next to each other, that is a regional problem and needs a different response than one isolated outlier. You can test that statistically.

## Approach

```mermaid
flowchart LR
    A[districts.gpkg<br/>ags, name, state, population] --> V[validate + reproject<br/>EPSG:25832]
    B[services.gpkg<br/>hospital, pharmacy, school, station] --> V
    V --> J[sjoin within<br/>counts per district]
    V --> R[residential sample points<br/>weighted by population]
    R --> N[sjoin_nearest<br/>distance to nearest service]
    J --> I[indicators<br/>per 100k, density class]
    N --> I
    I --> G[gap index<br/>signed z-scores]
    G --> M[queen contiguity<br/>Moran's I + LISA]
    M --> O[CSV / GeoPackage / maps / summary.json]
```

- **Data contract** (`io.py`): every source has to produce two layers with fixed columns. Validation catches missing columns, duplicate district keys, negative population, wrong geometry types and a missing CRS, then reprojects everything to **ETRS89 / UTM 32N (EPSG:25832)**, the metric CRS German agencies use. That keeps areas in m² and distances in metres.
- **Supply** (`metrics.py`): a point-in-polygon `sjoin` counts services per district (districts with none are kept as zero, not dropped), then computes services per 100k residents and density classes (rural < 150, intermediate 150–500, urban ≥ 500 inhabitants/km²).
- **Accessibility**: each district gets sample points carrying equal shares of its population. `sjoin_nearest` (STRtree) finds the nearest hospital and pharmacy *anywhere*, including across district borders. Results are a population-weighted mean distance and the share of residents beyond a threshold (20 km for hospitals, 5 km for pharmacies, straight line).
- **Gap index**: the mean of signed z-scores over 4 per-capita rates and 2 distances. Equal weights keep it easy to explain. A supply-only variant is computed as a sensitivity check.
- **Spatial statistics** (`spatial_stats.py`): queen contiguity weights from the spatial index, global **Moran's I** with a permutation test, and **local Moran's I (LISA)** with conditional permutations to label hot spots (HH) and cold spots (LL). Written in NumPy so the maths is visible; PySAL `esda` would be the production choice.
- **Ground truth for validation**: the generator *plants* four smooth regional cold spots of under-provision and marks the affected districts `planted_underserved`. That lets the pipeline be **scored**: does each method find the gaps that were put there?

## Results

From `make run` (400 synthetic districts, 83.2 M synthetic residents, 49,901 synthetic service points, 999 permutations, runtime about 4 s in a cloud container):

| Density class | Districts | Pop. (M) | Hospitals / 100k | Pharmacies / 100k | Stations / 100k | Mean dist. to hospital | Residents > 20 km from hospital |
|---|---:|---:|---:|---:|---:|---:|---:|
| rural | 163 | 26.7 | 1.51 | 18.3 | 7.91 | 12.2 km | 12.2 % |
| intermediate | 148 | 25.0 | 1.84 | 18.8 | 6.49 | 10.2 km | 8.3 % |
| urban | 89 | 31.5 | 3.23 | 18.8 | 3.32 | 2.7 km | 0.0 % |

- Overall: 2.26 hospitals and 18.7 pharmacies per 100k. Population-weighted mean distance to the nearest hospital is **8.0 km**. **6.4 %** of residents live more than 20 km from a hospital and **18.5 %** more than 5 km from a pharmacy.
- Spearman correlation with population density: hospitals per 100k **+0.39** (the generator gives hospitals an urban bias), stations per 100k **−0.56**, distance to hospital **−0.69**.
- Spatial clustering is strong. Moran's I of the gap index is **0.371** (expected −0.0025, z = 12.8, p = 0.001), and for hospital distance it is **0.478** (z = 15.6, p = 0.001).
- LISA finds **47 cold-spot (LL)** and **45 hot-spot (HH)** districts. 296 districts are not significant.
- The bottom 10 % on the gap index (40 districts) holds **7.65 M** residents.

**Validation against the planted truth (21 districts):**

| Method | Flagged | Found | Precision | Recall |
|---|---:|---:|---:|---:|
| Bottom 10 % of the full gap index | 40 | 10 | 0.25 | 0.48 |
| Bottom 10 % of the supply-only index | 40 | 16 | 0.40 | 0.76 |
| LISA cold spots (LL, p ≤ 0.05) | 47 | 17 | 0.36 | 0.81 |

The most useful finding is a methods finding. **The distance terms make the gap index penalise every sparsely populated district, however well it is provisioned.** That halves recall compared with the supply-only index. LISA does best because the planted gaps are regional, and a spatial test uses the neighbours as extra evidence. Precision is low by design: 40–47 flags against 21 planted districts, and districts just outside a planted cold spot are also short of services. In a real study this is the argument for reporting supply and access as separate dimensions instead of folding them into one score.

| Gap index (red = below average) | LISA clusters |
|---|---|
| ![gap index](docs/gap_index.png) | ![LISA clusters](docs/lisa_clusters.png) |

## How to run

```bash
make install        # pip install -r requirements.txt  (Python 3.11+)
make test           # 28 tests, about 3 s, no network
make run            # synthetic data -> outputs/
make real           # optional, needs internet: BKG VG250-EW + OSM Overpass -> outputs/real/
```

Options: `python -m geoanalysis.pipeline --source <synthetic|dir> --out <dir> --permutations 999 --n-districts 400 --seed 42 [--no-maps]`.

Outputs: `summary.json`, `district_indicators.csv/.gpkg` (open the GeoPackage in QGIS), `most_underserved.csv`, `by_density_class.csv`, `by_region.csv`, and `maps/*.png`.

## Project structure

```
geoanalysis/
  io.py             data contract, validation, CRS, GeoPackage I/O
  synthetic.py      deterministic synthetic districts, population, services, planted gaps
  metrics.py        spatial joins, per-capita supply, nearest-distance access, gap index
  spatial_stats.py  queen weights, global Moran's I, LISA (NumPy)
  maps.py           choropleths (quintiles, diverging, LISA)
  pipeline.py       CLI orchestrating everything
scripts/download_data.py   real data: BKG VG250-EW + OSM Overpass -> same contract
tests/              28 pytest tests (toy grids with known answers + end-to-end)
docs/               maps from the synthetic run
```

## What I'd do next

- Replace uniform residential points with the **Zensus 2022 100 m population grid**, so residents sit where they actually live.
- Use **road-network travel times** (OSRM or r5py) instead of straight-line distance; the G-BA hospital standards are stated in drive minutes.
- Weight services by capacity (beds, opening hours), not just by count.
- Swap the hand-written statistics for PySAL `esda`/`libpysal`, and add spatial regression (spatial lag model) to explain the gaps.
- Run the real pipeline and publish an interactive Folium/kepler.gl map.

## Interview notes

- **Why EPSG:25832?** Areas and distances in WGS84 degrees are wrong and the error depends on latitude. UTM 32N is the official German metric CRS, so all geometry work happens there, and the contract enforces it at load time.
- **Why `sjoin_nearest` and not "facilities inside my district"?** People cross administrative borders. Counting only within the district would flag a suburb next to a big-city hospital as unserved.
- **Why test with a planted truth?** Synthetic data has a known answer. It turned an untestable map into a measurable result, and it exposed that my first index design (supply plus distance) mostly measured rurality.
- **Moran's I in one sentence:** it correlates each district's value with the average of its neighbours. Significance comes from shuffling values across the map 999 times, which avoids normality assumptions.
- **Engineering:** a validated input contract means real BKG/OSM data and the synthetic generator go through the same code. Tests use toy grids with hand-checkable answers (the centre of a 3×3 grid has 8 queen neighbours, the distance to a point at 30 km is 30 km).
