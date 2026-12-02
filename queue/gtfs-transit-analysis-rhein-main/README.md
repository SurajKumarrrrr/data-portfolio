# GTFS Transit Analysis – Rhein-Main

Turn a raw GTFS timetable into service-level KPIs: headways per stop, population coverage by frequency, and travel-time maps from a Connection Scan router. Built with DuckDB SQL and pandas.

![CI](https://github.com/SurajKumarrrrr/gtfs-transit-analysis-rhein-main/actions/workflows/ci.yml/badge.svg)

> **About the data:** the feed analysed here is **synthetic**. Anchor stations sit at real Rhein-Main coordinates (Frankfurt Hbf, Mainz Hbf, Darmstadt Hbf, …) so the maps look familiar, but lines, intermediate stops, timetables and the population layer are generated deterministically (fixed seed). The numbers below describe this synthetic "Rhein-Main Synthetic Transit" network, **not** the real RMV. The same pipeline runs on a real GTFS feed (see [How to run](#how-to-run)).

## Problem

Transport authorities like RMV publish timetables as GTFS: a handful of CSV files (`stops`, `routes`, `trips`, `stop_times`, `calendar`, …). Planners and analysts want answers to questions like these:

- How often does a bus or train actually come at each stop during the day?
- What share of residents lives within walking distance of *frequent* service, not just *any* service?
- How far can I get from Frankfurt Hbf in 30/45/60 minutes at 08:00 on a weekday?
- How much thinner is the Sunday service, and how much slower are buses in rush hour?

None of that is in the raw files. You have to resolve the service calendar, deal with times like `25:10:00`, join four tables, and route through the timetable.

## Approach

```mermaid
flowchart LR
    A[GTFS dir / zip<br/>or synthetic generator] --> B[load_feed<br/>typed pandas, GTFS time parsing]
    B --> C[validate_feed<br/>FKs, sequences, time order, bbox]
    C --> D[service calendar<br/>calendar + calendar_dates]
    D --> E[(DuckDB in-memory)]
    E --> F[SQL: departures by hour<br/>headways via LAG<br/>route KPIs + haversine]
    F --> G[stop service levels]
    G --> H[coverage<br/>800 m rail / 400 m other]
    D --> I[Connection Scan<br/>earliest arrival + footpaths]
    I --> J[door-to-door accessibility]
    H --> K[reports/: CSVs, summary.md/json, PNG maps]
    J --> K
```

- **Loading** (`feed.py`): reads a directory or a `.zip`, keeps IDs as strings, parses GTFS times to seconds after midnight (hours ≥ 24 allowed), and maps basic and extended route types to modes. `--clip` cuts a Germany-wide feed down to the Rhein-Main bounding box.
- **Validation** (`validate.py`): duplicate IDs, orphaned foreign keys, invalid coordinates, non-increasing `stop_sequence`, vehicles arriving before their previous departure, and unused stops. Errors stop the pipeline. Warnings go into `validation.csv`.
- **Service calendar** (`service.py`): resolves which `service_id`s run on a date, including holiday exceptions (e.g. 25 Dec runs Sunday service).
- **SQL metrics** (`src/gtfs_transit/sql/`): DuckDB window functions compute boardable departures per stop and hour (the last stop of a trip is excluded), headways with `LAG` per stop/route/direction, and per-route KPIs (vehicle-km, vehicle-hours, commercial speed, peak vs off-peak) with a haversine written in SQL.
- **Coverage** (`coverage.py`): share of residents within 800 m of a rail stop or 400 m of any other stop, at four service levels: any service, and best daytime headway of at most 30, 15 or 10 minutes.
- **Routing** (`routing.py`): the Connection Scan Algorithm (Dibbelt et al.). It does one linear scan over time-sorted connections, uses a 2-minute change buffer, and adds walking transfers up to 400 m between stops. On top of that it computes door-to-door minutes for every resident point.

## Results

These are the numbers from `make run` on the synthetic feed. The weekday is Wednesday 2026-12-09 and the comparison day is Sunday 2026-12-13.

**Network and validation:** 278 stops and 20 routes (5 S-Bahn-style, 3 U-Bahn, 2 tram, 10 bus). Validation found 0 errors and 0 warnings.

| | Weekday | Sunday | Change |
|---|---:|---:|---:|
| Trips | 3,012 | 1,312 | −56 % |
| Boardable departures | 46,296 | 20,378 | −56 % |

The weekday trips split into 1,100 bus, 948 subway, 520 rail and 444 tram trips. The busiest stops are Frankfurt Hauptwache (1,047 departures/day), Frankfurt Hbf (1,007) and Konstablerwache (851).

**Best daytime headway (07–19 h, shortest median wait of any line):** 37 stops at ≤ 5 min, 49 at 6–10 min, 45 at 11–15 min and 147 at 16–30 min.

**Coverage of the 2.1 M synthetic residents:**

| Area | Residents | Any stop | ≤ 10 min | ≤ 15 min | ≤ 30 min |
|---|---:|---:|---:|---:|---:|
| Frankfurt | 770,000 | 27.7 % | 18.0 % | 25.4 % | 27.7 % |
| Offenbach | 132,000 | 30.3 % | 14.6 % | 20.7 % | 30.3 % |
| Wiesbaden | 285,000 | 14.5 % | 0.0 % | 4.6 % | 14.5 % |
| Mainz | 220,000 | 15.7 % | 0.0 % | 7.5 % | 15.7 % |
| Darmstadt | 160,000 | 16.4 % | 0.0 % | 5.3 % | 16.4 % |
| Rural background | 300,000 | 3.7 % | 1.1 % | 2.8 % | 3.7 % |
| **All** | **2,096,000** | **19.5 %** | **8.1 %** | **14.4 %** | **19.5 %** |

Coverage is low because the synthetic network has only 20 lines spread across a whole region. The useful signal is the *gap between columns*. Wiesbaden, Mainz and Darmstadt have stops but no service at 10 minutes or better, because they are served only by S-Bahn and buses. Frankfurt's U-Bahn core is what moves its ≤ 10 min share to 18 %.

**Travel time from Frankfurt Hbf, departing 08:00:** Offenbach in 13 min, Flughafen in 15, Bad Homburg in 23, Hanau in 31, Wiesbaden and Friedberg in 45, Mainz in 48 and Darmstadt in 50. Door to door, 15.0 % of synthetic residents can be reached within 30 min, 26.6 % within 45 min and 33.1 % within 60 min. 218 of 278 stops are reached within an hour.

**Operating speed** is vehicle-km over vehicle-hours, using straight-line distance: rail 41.9 km/h, subway 24.0 km/h, bus 14.6 km/h and tram 14.1 km/h. Bus and tram routes average **13.1 km/h in the 07–09 peak vs 15.5 km/h off-peak**. The generator builds in a peak slowdown for road-based modes, and the SQL recovers it from the timetable alone.

| Best headway per stop | Travel time from Frankfurt Hbf |
|---|---|
| ![coverage map](docs/coverage_map.png) | ![travel time map](docs/travel_time_map.png) |

![departures by hour](docs/departures_by_hour.png)

## How to run

```bash
make install      # pip install -r requirements.txt
make test         # 38 pytest tests, no network needed
make run          # generates data/rmst_gtfs if missing, writes reports/
```

Options:

```bash
PYTHONPATH=src python -m gtfs_transit run --date 2026-12-25 --origin "Mainz Hbf" --depart 17:30
PYTHONPATH=src python -m gtfs_transit validate path/to/gtfs.zip
```

**Real data:** `python scripts/download_data.py` fetches the free Germany-wide local-transport feed from gtfs.de (CC BY 4.0, large). RMV also publishes a GTFS feed on its open-data portal. Then run:

```bash
PYTHONPATH=src python -m gtfs_transit run --feed data/germany_nv.zip --clip --date <date inside the feed>
```

With a real feed, the timetable metrics and routing are real. The population layer stays synthetic until it is swapped for Zensus 2022 grid data (see below).

## Project structure

```
src/gtfs_transit/
  feed.py          GTFS loading, time parsing, bbox clipping, mode mapping
  validate.py      feed checks -> list of Issue(severity, check, count, message)
  service.py       calendar / calendar_dates resolution
  sql/             departures_by_hour.sql, headways.sql, route_stats.sql (DuckDB)
  metrics.py       runs the SQL, builds per-stop service levels
  coverage.py      catchment coverage + door-to-door accessibility
  routing.py       Connection Scan Algorithm with footpaths
  geo.py           haversine, local metric projection, nearest-neighbour
  plots.py         matplotlib maps and charts
  synthetic.py     deterministic RMV-style feed + population generator
  pipeline.py      end-to-end run, summary.json / summary.md
  __main__.py      CLI: generate | validate | run
tests/             38 tests incl. a hand-built mini GTFS feed with known answers
scripts/download_data.py
docs/              figures used in this README
```

## What I'd do next

- Replace the synthetic residents with the **Zensus 2022 100 m grid** and use real walking distances (OSM network via `osmnx`) instead of straight-line radii.
- Implement **RAPTOR** or profile CSA to get travel-time *distributions* over a departure window instead of a single 08:00 snapshot.
- Add `shapes.txt` support for exact route geometry and true track-km speeds.
- Export stop KPIs to GeoParquet and serve an interactive map (kepler.gl / Folium).
- Run the MobilityData GTFS validator in CI against a pinned real feed and diff KPIs between timetable versions.

## Interview notes

- **Why DuckDB for the metrics?** Headways are a textbook window-function problem (`LAG` partitioned by stop, route and direction). DuckDB runs that SQL directly on pandas DataFrames, needs no server, and the SQL files can move to a warehouse such as BigQuery or Snowflake unchanged.
- **GTFS gotchas handled:** times past midnight (`25:10:00`) can't go through datetime parsing. Service days come from `calendar` plus `calendar_dates` exceptions. A trip's last stop isn't a boardable departure. I count headway per route-direction so that two lines sharing a stop don't look like one 5-minute service.
- **Coverage by frequency, not just presence:** "has a stop nearby" hides a lot. The step from "any stop" to "≤ 10 min" is where the planning insight is. Catchments differ by mode (800 m rail, 400 m bus), which follows common planning practice.
- **Connection Scan:** a single pass over connections sorted by departure time, O(connections). It is simple to test: the mini-feed tests check that a 2-minute change makes a connection and a 3-minute change misses it.
- **Testability:** a 6-stop hand-built feed has answers I can compute on paper (headway 10 min, arrival 21 min). The synthetic generator is seeded, and CI runs lint, tests and a smoke run of the full pipeline.
