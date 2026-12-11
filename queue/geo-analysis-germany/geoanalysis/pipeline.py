"""End-to-end analysis: load/generate -> spatial joins -> indicators -> spatial stats -> outputs.

python -m geoanalysis.pipeline --source synthetic --out outputs
python -m geoanalysis.pipeline --source data/real --out outputs/real
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

from geoanalysis import maps
from geoanalysis.io import (
    SERVICE_TYPES,
    load_layers,
    save_layers,
    to_plain_frame,
    validate_districts,
    validate_services,
)
from geoanalysis.metrics import (
    accessibility,
    add_supply_indicators,
    flag_underserved,
    gap_index,
    residential_points,
    score_against_truth,
    summarise_by,
)
from geoanalysis.spatial_stats import local_morans, morans_i, queen_weights
from geoanalysis.synthetic import SyntheticConfig, generate

log = logging.getLogger("geoanalysis")

# Straight-line thresholds: rough proxies for "far" (road distance is longer).
ACCESS_THRESHOLDS_KM = {"hospital": 20.0, "pharmacy": 5.0}

GAP_COMPONENTS = {
    "hospital_per_100k": 1,
    "pharmacy_per_100k": 1,
    "school_per_100k": 1,
    "train_station_per_100k": 1,
    "hospital_dist_km": -1,
    "pharmacy_dist_km": -1,
}


def build_indicators(
    districts: gpd.GeoDataFrame, services: gpd.GeoDataFrame, seed: int = 7
) -> gpd.GeoDataFrame:
    """All per-district indicators including the gap index."""
    out = add_supply_indicators(districts, services)
    residents = residential_points(districts, seed=seed)
    for stype, km in ACCESS_THRESHOLDS_KM.items():
        out = out.merge(accessibility(residents, services, stype, km), on="ags", how="left")
    out["gap_index"] = gap_index(out, GAP_COMPONENTS)
    out["underserved"] = flag_underserved(out["gap_index"], quantile=0.1)
    # Sensitivity check: supply per capita only, without the distance terms that penalise
    # every sparsely populated district regardless of how well it is provisioned.
    supply_only = {k: v for k, v in GAP_COMPONENTS.items() if k.endswith("_per_100k")}
    out["gap_index_supply_only"] = gap_index(out, supply_only)
    return out


def run(
    source: str,
    out_dir: Path,
    permutations: int = 999,
    cfg: SyntheticConfig | None = None,
    make_maps: bool = True,
) -> dict[str, Any]:
    """Run the analysis and write CSV/JSON/GeoPackage/PNG outputs. Returns the summary dict."""
    t0 = time.perf_counter()
    if source == "synthetic":
        cfg = cfg or SyntheticConfig()
        d_raw, s_raw = generate(cfg)
        save_layers(d_raw, s_raw, out_dir / "input")
        districts, services = validate_districts(d_raw), validate_services(s_raw)
    else:
        districts, services = load_layers(Path(source))
    log.info("loaded %d districts, %d services", len(districts), len(services))

    ind = build_indicators(districts, services)
    w = queen_weights(ind)
    global_gap = morans_i(ind["gap_index"].to_numpy(), w, permutations=permutations)
    global_hosp = morans_i(ind["hospital_dist_km"].to_numpy(), w, permutations=permutations)
    lisa = local_morans(ind["gap_index"].to_numpy(), w, permutations=max(99, permutations // 2))
    ind["lisa_cluster"] = lisa["cluster"].to_numpy()
    ind["lisa_p"] = lisa["p_value"].to_numpy()

    by_class = summarise_by(ind, "density_class")
    by_region = summarise_by(ind, "state")
    spearman = {
        col: round(float(ind["density"].corr(ind[col], method="spearman")), 3)
        for col in [f"{s}_per_100k" for s in SERVICE_TYPES] + ["hospital_dist_km"]
    }
    total_pop = ind["population"].sum()
    summary: dict[str, Any] = {
        "source": source,
        "districts": len(ind),
        "population": int(total_pop),
        "services": {k: int(v) for k, v in services["service_type"].value_counts().sort_index().items()},
        "national_per_100k": {s: round(ind[f"n_{s}"].sum() / total_pop * 1e5, 2) for s in SERVICE_TYPES},
        "pop_weighted_hospital_dist_km": round(
            float((ind["hospital_dist_km"] * ind["population"]).sum() / total_pop), 2
        ),
        "share_pop_far_from_hospital": round(
            float((ind["hospital_share_far"] * ind["population"]).sum() / total_pop), 4
        ),
        "share_pop_far_from_pharmacy": round(
            float((ind["pharmacy_share_far"] * ind["population"]).sum() / total_pop), 4
        ),
        "spearman_density_vs": spearman,
        "morans_i_gap_index": {k: round(v, 4) for k, v in global_gap.__dict__.items()},
        "morans_i_hospital_dist": {k: round(v, 4) for k, v in global_hosp.__dict__.items()},
        "lisa_clusters": {k: int(v) for k, v in ind["lisa_cluster"].value_counts().sort_index().items()},
        "underserved_districts": int(ind["underserved"].sum()),
        "underserved_population_m": round(float(ind.loc[ind["underserved"], "population"].sum() / 1e6), 2),
    }
    if "planted_underserved" in ind.columns:
        summary["validation_gap_flag"] = score_against_truth(ind["underserved"], ind["planted_underserved"])
        summary["validation_supply_only_flag"] = score_against_truth(
            flag_underserved(ind["gap_index_supply_only"], quantile=0.1), ind["planted_underserved"]
        )
        summary["validation_lisa_ll"] = score_against_truth(
            ind["lisa_cluster"] == "LL", ind["planted_underserved"]
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    plain = to_plain_frame(ind)
    plain.round(4).to_csv(out_dir / "district_indicators.csv", index=False)
    cols = [
        "ags",
        "name",
        "state",
        "population",
        "density",
        "hospital_per_100k",
        "pharmacy_per_100k",
        "hospital_dist_km",
        "hospital_share_far",
        "gap_index",
        "lisa_cluster",
    ]
    plain.nsmallest(15, "gap_index")[cols].round(3).to_csv(out_dir / "most_underserved.csv", index=False)
    by_class.round(3).to_csv(out_dir / "by_density_class.csv", index=False)
    by_region.round(3).to_csv(out_dir / "by_region.csv", index=False)
    gpkg = ind.copy()
    gpkg["density_class"] = gpkg["density_class"].astype(str)
    gpkg.to_file(out_dir / "district_indicators.gpkg", driver="GPKG")

    if make_maps:
        note = "Synthetic data - generated, not real German districts." if source == "synthetic" else ""
        m = out_dir / "maps"
        maps.sequential_map(
            ind, "hospital_per_100k", "Hospitals per 100k residents", m / "hospitals_per_100k.png", note
        )
        maps.sequential_map(
            ind,
            "hospital_dist_km",
            "Pop.-weighted distance to nearest hospital (km)",
            m / "hospital_distance.png",
            note,
        )
        maps.diverging_map(
            ind, "gap_index", "Service gap index (red = below average)", m / "gap_index.png", note
        )
        maps.lisa_map(
            ind, "lisa_cluster", "LISA clusters of the gap index (p <= 0.05)", m / "lisa_clusters.png", note
        )

    summary["runtime_s"] = round(time.perf_counter() - t0, 2)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--source", default="synthetic", help="'synthetic' or a directory with districts.gpkg + services.gpkg"
    )
    p.add_argument("--out", type=Path, default=Path("outputs"))
    p.add_argument("--permutations", type=int, default=999)
    p.add_argument("--n-districts", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-maps", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = SyntheticConfig(n_districts=args.n_districts, seed=args.seed)
    summary = run(args.source, args.out, args.permutations, cfg, make_maps=not args.no_maps)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    with pd.option_context("display.width", 140, "display.max_columns", 20):
        print(pd.read_csv(args.out / "by_density_class.csv").to_string(index=False))


if __name__ == "__main__":
    main()
