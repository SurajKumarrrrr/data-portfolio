"""Download a real GTFS feed to run the same analysis on actual timetables.

The default is the free Germany-wide local-transport feed published by
gtfs.de (CC BY 4.0). It is large (hundreds of MB unzipped), so run the
analysis with --clip to cut it down to the Rhein-Main bounding box:

    python scripts/download_data.py
    python -m gtfs_transit run --feed data/germany_nv.zip --clip --date <a date in the feed>

RMV also publishes its own GTFS feed via its open-data portal (registration
required); download it manually and pass the .zip with --feed.
Tests never use the network.
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

DEFAULT_URL = "https://download.gtfs.de/germany/nv_free/latest.zip"


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as resp, dest.open("wb") as fh:  # noqa: S310
        shutil.copyfileobj(resp, fh)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--out", type=Path, default=Path("data/germany_nv.zip"))
    args = parser.parse_args()
    print(f"Downloaded {download(args.url, args.out)}")
