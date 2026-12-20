"""Stage 2 - clean the raw listings, derive features and split train/test.

Only row-level, label-independent cleaning happens here. Anything learned from data
(imputation medians, one-hot vocabularies, scaling) lives inside the sklearn pipeline
in the train stage, so the test set never leaks into preprocessing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from dvcml.features import FEATURES, TARGET, add_derived_features
from dvcml.io import write_json
from dvcml.params import PrepareParams, load_params

BRAND_CANONICAL: dict[str, str] = {
    "vw": "Volkswagen",
    "volkswagen": "Volkswagen",
    "mercedes": "Mercedes-Benz",
    "mercedes-benz": "Mercedes-Benz",
    "mercedes benz": "Mercedes-Benz",
    "bmw": "BMW",
    "škoda": "Skoda",
    "skoda": "Skoda",
    "audi": "Audi",
    "opel": "Opel",
    "ford": "Ford",
    "toyota": "Toyota",
    "renault": "Renault",
    "hyundai": "Hyundai",
}


def normalise_brand(brand: pd.Series) -> pd.Series:
    """Map spelling variants (case, whitespace, aliases) to one canonical brand name."""
    key = brand.astype(str).str.strip().str.lower()
    return key.map(BRAND_CANONICAL).fillna(brand.astype(str).str.strip())


def clean(df: pd.DataFrame, params: PrepareParams) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return the cleaned frame and a count of rows removed per rule."""
    report: dict[str, int] = {"rows_in": len(df)}
    out = df.copy()
    out["brand"] = normalise_brand(out["brand"])

    # duplicates = identical ad content re-posted under a new id
    before = len(out)
    out = out.drop_duplicates(subset=[c for c in out.columns if c != "listing_id"])
    report["removed_duplicates"] = before - len(out)

    before = len(out)
    out = out[out[TARGET].between(params.min_price, params.max_price)]
    report["removed_price_out_of_range"] = before - len(out)

    before = len(out)
    km = out["mileage_km"]
    out = out[km.isna() | km.between(0, params.max_mileage_km)]
    report["removed_invalid_mileage"] = before - len(out)

    report["rows_out"] = len(out)
    report["missing_mileage_kept"] = int(out["mileage_km"].isna().sum())
    report["missing_power_kept"] = int(out["power_kw"].isna().sum())
    return out.reset_index(drop=True), report


def split(
    df: pd.DataFrame, test_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random split stratified by brand so rare brands appear in both sets."""
    train, test = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["brand"]
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def run(raw_path: str, out_dir: str, report_path: str, params_path: str) -> dict[str, int]:
    params = load_params(params_path)
    raw = pd.read_csv(raw_path)
    cleaned, report = clean(raw, params.prepare)
    featured = add_derived_features(cleaned, params.generate.reference_year)
    train, test = split(featured, params.prepare.test_size, params.seed)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["listing_id", *FEATURES, TARGET]
    train[cols].to_parquet(out / "train.parquet", index=False)
    test[cols].to_parquet(out / "test.parquet", index=False)

    report |= {"train_rows": len(train), "test_rows": len(test)}
    write_json(report, report_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--raw", default="data/raw/listings.csv")
    parser.add_argument("--out-dir", default="data/prepared")
    parser.add_argument("--report", default="reports/prepare.json")
    args = parser.parse_args()
    report = run(args.raw, args.out_dir, args.report, args.params)
    print(f"prepare: {report}")


if __name__ == "__main__":
    main()
