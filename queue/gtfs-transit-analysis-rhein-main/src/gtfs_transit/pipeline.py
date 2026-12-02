"""End-to-end analysis: load -> validate -> metrics -> coverage -> routing -> report."""

from __future__ import annotations

import datetime as dt
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from gtfs_transit import coverage, metrics, plots, routing
from gtfs_transit.feed import Feed, FeedError, clip_to_bbox, load_feed, mode_of
from gtfs_transit.service import active_trips
from gtfs_transit.synthetic import ANCHORS, BBOX, build_population, write_feed
from gtfs_transit.validate import has_errors, validate_feed

log = logging.getLogger(__name__)

TOWN_STOPS = ["Frankfurt Hbf", "Offenbach Marktplatz", "Frankfurt Flughafen",
              "Bad Homburg Bahnhof", "Wiesbaden Hbf", "Mainz Hbf", "Darmstadt Hbf",
              "Hanau Hbf", "Friedberg Bahnhof"]


@dataclass
class RunConfig:
    feed: Path = Path("data/rmst_gtfs")
    out_dir: Path = Path("reports")
    date: dt.date = dt.date(2026, 12, 9)          # a Wednesday
    compare_date: dt.date = dt.date(2026, 12, 13)  # the following Sunday
    origin: str = "Frankfurt Hbf"
    depart: str = "08:00"
    window: tuple[int, int] = (7, 19)
    clip: bool = False
    bbox: tuple[float, float, float, float] = field(default=BBOX)


def _depart_seconds(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 3600 + int(m) * 60


def find_stop(stops: pd.DataFrame, name: str) -> str:
    exact = stops[stops["stop_name"] == name]
    if not exact.empty:
        return str(exact["stop_id"].iloc[0])
    partial = stops[stops["stop_name"].str.contains(name, case=False, regex=False)]
    if partial.empty:
        raise FeedError(f"No stop matching {name!r}")
    return str(partial["stop_id"].iloc[0])


def ensure_feed(cfg: RunConfig) -> Feed:
    if not cfg.feed.exists():
        log.info("Feed %s not found - generating the synthetic feed there", cfg.feed)
        write_feed(cfg.feed)
    feed = load_feed(cfg.feed)
    return clip_to_bbox(feed, cfg.bbox) if cfg.clip else feed


def run(cfg: RunConfig) -> dict:
    """Run the full analysis and write CSVs, figures and summary to cfg.out_dir."""
    out = cfg.out_dir
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    feed = ensure_feed(cfg)
    issues = validate_feed(feed, cfg.bbox)
    pd.DataFrame([i.__dict__ for i in issues],
                 columns=["severity", "check", "count", "message"]).to_csv(
        out / "validation.csv", index=False)
    if has_errors(issues):
        raise FeedError("Feed has validation errors, see validation.csv")

    con = metrics.connect(feed, cfg.date)
    deps = metrics.departures_by_hour(con)
    headways = metrics.route_headways(con, *cfg.window)
    levels = metrics.stop_service_levels(feed, deps, headways)
    stats = metrics.route_stats(con)
    con_cmp = metrics.connect(feed, cfg.compare_date)
    deps_cmp = metrics.departures_by_hour(con_cmp)

    pop = build_population()
    cov = coverage.coverage_table(pop, levels)

    trips = active_trips(feed, cfg.date)
    tt = routing.build_timetable(feed.stops, feed.stop_times, trips["trip_id"])
    origin_id = find_stop(feed.stops, cfg.origin)
    depart_s = _depart_seconds(cfg.depart)
    travel = routing.earliest_arrival(tt, origin_id, depart_s)
    door = coverage.accessibility_from_origin(pop, feed.stops, travel)

    levels.to_csv(out / "stop_levels.csv", index=False)
    stats.to_csv(out / "route_stats.csv", index=False)
    cov.to_csv(out / "coverage.csv", index=False)
    travel.rename_axis("stop_id").reset_index().merge(
        feed.stops[["stop_id", "stop_name"]], on="stop_id").to_csv(
        out / "travel_times.csv", index=False)

    labels = {n: ANCHORS[n][:2] for n in TOWN_STOPS
              if n in ANCHORS and n in set(feed.stops["stop_name"])}
    st_active = feed.stop_times[feed.stop_times["trip_id"].isin(trips["trip_id"])]
    plots.coverage_map(levels, pop, feed.stops, st_active, trips, labels,
                       figs / "coverage_map.png")
    plots.travel_time_map(levels, travel, cfg.origin, f"{cfg.depart} on {cfg.date}", labels,
                          feed.stops, st_active, trips, figs / "travel_time_map.png")
    plots.departures_profile({f"Weekday ({cfg.date:%a %d %b})": metrics.hourly_by_mode(deps),
                              f"Sunday ({cfg.compare_date:%a %d %b})":
                                  metrics.hourly_by_mode(deps_cmp)},
                             figs / "departures_by_hour.png")

    summary = summarise(cfg, feed, issues, deps, deps_cmp, levels, stats, cov, travel, door,
                        pop)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out / "summary.md").write_text(to_markdown(summary), encoding="utf-8")
    return summary


def summarise(cfg, feed, issues, deps, deps_cmp, levels, stats, cov, travel, door, pop) -> dict:
    trips_day = active_trips(feed, cfg.date).merge(feed.routes, on="route_id")
    trips_cmp = active_trips(feed, cfg.compare_date).merge(feed.routes, on="route_id")
    served = levels[levels["daily_departures"] > 0]
    band_counts = served["headway_band"].value_counts()
    overall = cov[cov["town"] == "ALL"].iloc[0]
    name_to_id = dict(zip(feed.stops["stop_name"], feed.stops["stop_id"], strict=False))
    to_towns = {n: round(float(travel[name_to_id[n]]), 1) for n in TOWN_STOPS
                if n in name_to_id and n != cfg.origin}
    residents = pop["residents"].to_numpy()
    reach = {f"within_{m}_min": round(float(residents[door <= m].sum() / residents.sum()), 3)
             for m in (30, 45, 60)}
    by_mode = stats.groupby("mode")[["vehicle_km", "vehicle_hours"]].sum()
    speed = (by_mode["vehicle_km"] / by_mode["vehicle_hours"]).round(1)
    road = stats[stats["mode"].isin(["bus", "tram"])]
    busiest = levels.sort_values("daily_departures", ascending=False).head(5)
    return {
        "feed": str(cfg.feed),
        "date": str(cfg.date),
        "compare_date": str(cfg.compare_date),
        "validation": {"errors": sum(i.severity == "error" for i in issues),
                       "warnings": sum(i.severity == "warning" for i in issues)},
        "network": {"stops": int(len(feed.stops)), "routes": int(len(feed.routes)),
                    "stops_served": int(len(served))},
        "trips_by_mode": mode_of(trips_day["route_type"]).value_counts().to_dict(),
        "trips_total": int(len(trips_day)),
        "trips_total_compare": int(len(trips_cmp)),
        "departures_total": int(deps["departures"].sum()),
        "departures_total_compare": int(deps_cmp["departures"].sum()),
        "stops_by_headway_band": {b: int(band_counts.get(b, 0))
                                  for b in plots.BAND_ORDER + ["no daytime service"]},
        "coverage_all": {k: float(overall[k]) for k in cov.columns if k not in ("town",
                                                                                 "residents")},
        "coverage_by_town": cov.to_dict(orient="records"),
        "origin": cfg.origin,
        "depart": cfg.depart,
        "travel_min_to": to_towns,
        "stops_reached_within_60_min": int(np.sum(travel <= 60)),
        "residents_reached": reach,
        "speed_kmh_by_mode": speed.to_dict(),
        "road_speed_peak_vs_offpeak": {
            "peak_kmh": round(float(road["speed_peak_kmh"].mean()), 1),
            "offpeak_kmh": round(float(road["speed_offpeak_kmh"].mean()), 1),
        },
        "busiest_stops": busiest[["stop_name", "daily_departures", "modes"]].to_dict(
            orient="records"),
    }


def to_markdown(s: dict) -> str:
    lines = [f"# GTFS analysis - {s['date']} (compare {s['compare_date']})", "",
             f"- Feed: `{s['feed']}` - {s['network']['stops']} stops, "
             f"{s['network']['routes']} routes, validation errors: "
             f"{s['validation']['errors']}, warnings: {s['validation']['warnings']}",
             f"- Trips: {s['trips_total']} (compare day: {s['trips_total_compare']}); "
             f"departures: {s['departures_total']} (compare day: "
             f"{s['departures_total_compare']})",
             "", "## Stops by best daytime headway", ""]
    lines += [f"- {k}: {v}" for k, v in s["stops_by_headway_band"].items()]
    lines += ["", "## Coverage (share of synthetic residents)", "",
              "| town | residents | any | <=10 min | <=15 min | <=30 min |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in s["coverage_by_town"]:
        lines.append(f"| {r['town']} | {r['residents']:,} | {r['any_service']:.1%} | "
                     f"{r['headway_le_10min']:.1%} | {r['headway_le_15min']:.1%} | "
                     f"{r['headway_le_30min']:.1%} |")
    lines += ["", f"## Travel time from {s['origin']} at {s['depart']}", ""]
    lines += [f"- {k}: {v} min" for k, v in s["travel_min_to"].items()]
    lines += [f"- residents reached {k.replace('_', ' ')}: {v:.1%}"
              for k, v in s["residents_reached"].items()]
    lines += ["", "## Operating speed", ""]
    lines += [f"- {k}: {v} km/h" for k, v in s["speed_kmh_by_mode"].items()]
    rs = s["road_speed_peak_vs_offpeak"]
    lines += [f"- bus+tram mean route speed: peak {rs['peak_kmh']} km/h vs off-peak "
              f"{rs['offpeak_kmh']} km/h", ""]
    return "\n".join(lines)
