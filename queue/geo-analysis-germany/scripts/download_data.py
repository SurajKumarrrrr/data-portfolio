"""Download real inputs and convert them to the project's data contract.

* Districts + population: BKG "VG250-EW" (administrative areas with population, Open Data,
  licence dl-de/by-2-0). Layer ``vg250_krs``; fields AGS, GEN, SN_L, EWZ, GF.
* Services: OpenStreetMap via the Overpass API (ODbL) - hospitals, pharmacies, schools,
  railway stations. Keep usage polite: one query per type, long timeout.

Run:  python scripts/download_data.py --out data/real
Then: python -m geoanalysis.pipeline --source data/real --out outputs/real

Needs internet and is therefore not run in CI. BKG occasionally renames the archive; if
the default URL 404s, pass the current link from gdz.bkg.bund.de via --vg250-url.
"""

from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geoanalysis.io import save_layers, validate_districts, validate_services  # noqa: E402

VG250_URL = (
    "https://daten.gdz.bkg.bund.de/produkte/vg/vg250-ew_ebenen_1231/aktuell/"
    "vg250-ew_12-31.utm32s.gpkg.ebenen.zip"
)
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OSM_FILTERS = {
    "hospital": '["amenity"="hospital"]',
    "pharmacy": '["amenity"="pharmacy"]',
    "school": '["amenity"="school"]',
    "train_station": '["railway"="station"]',
}
STATES = {
    "01": "Schleswig-Holstein",
    "02": "Hamburg",
    "03": "Niedersachsen",
    "04": "Bremen",
    "05": "Nordrhein-Westfalen",
    "06": "Hessen",
    "07": "Rheinland-Pfalz",
    "08": "Baden-Württemberg",
    "09": "Bayern",
    "10": "Saarland",
    "11": "Berlin",
    "12": "Brandenburg",
    "13": "Mecklenburg-Vorpommern",
    "14": "Sachsen",
    "15": "Sachsen-Anhalt",
    "16": "Thüringen",
}


def download_districts(url: str, cache: Path) -> gpd.GeoDataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, timeout=300)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        gpkg_name = next(n for n in zf.namelist() if n.endswith(".gpkg"))
        target = cache / Path(gpkg_name).name
        target.write_bytes(zf.read(gpkg_name))
    raw = gpd.read_file(target, layer="vg250_krs")
    raw = raw[raw["GF"] == 4]  # GF=4: land area only (drops coastal water and lakes)
    out = gpd.GeoDataFrame(
        {
            "ags": raw["AGS"].astype(str),
            "name": raw["GEN"],
            "state": raw["SN_L"].astype(str).str.zfill(2).map(STATES),
            "population": raw["EWZ"].astype("int64"),
        },
        geometry=raw.geometry,
        crs=raw.crs,
    )
    return out.dissolve(
        by="ags", aggfunc={"name": "first", "state": "first", "population": "sum"}
    ).reset_index()


def download_services() -> gpd.GeoDataFrame:
    frames = []
    for stype, tag in OSM_FILTERS.items():
        query = f"""
        [out:json][timeout:900];
        area["ISO3166-1"="DE"][admin_level=2]->.de;
        (node{tag}(area.de); way{tag}(area.de); relation{tag}(area.de););
        out center;
        """
        resp = requests.post(OVERPASS_URL, data={"data": query}, timeout=1000)
        resp.raise_for_status()
        rows = []
        for el in resp.json()["elements"]:
            lat = el.get("lat", el.get("center", {}).get("lat"))
            lon = el.get("lon", el.get("center", {}).get("lon"))
            if lat is not None and lon is not None:
                rows.append({"service_type": stype, "lon": lon, "lat": lat})
        print(f"{stype}: {len(rows)} OSM features")
        frames.append(pd.DataFrame(rows))
    df = pd.concat(frames, ignore_index=True)
    return gpd.GeoDataFrame(
        df[["service_type"]], geometry=gpd.points_from_xy(df["lon"], df["lat"]), crs="EPSG:4326"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("data/real"))
    p.add_argument("--vg250-url", default=VG250_URL)
    args = p.parse_args()
    districts = validate_districts(download_districts(args.vg250_url, args.out / "raw"))
    services = validate_services(download_services())
    save_layers(districts, services, args.out)
    print(f"saved {len(districts)} districts and {len(services)} services to {args.out}")


if __name__ == "__main__":
    main()
