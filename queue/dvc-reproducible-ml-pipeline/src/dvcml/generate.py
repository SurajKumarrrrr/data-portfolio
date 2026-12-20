"""Stage 1 - generate a synthetic, deliberately messy used-car listings dataset.

The data is SYNTHETIC. Prices follow a hand-written pricing formula (brand base price,
exponential depreciation, mileage, power, fuel type, accidents, city premium) plus
log-normal noise. Real-world quirks are injected on purpose so the prepare stage has
something to do: inconsistent brand spelling, missing values, duplicates and
obviously wrong prices.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from dvcml.io import ensure_parent
from dvcml.params import load_params

# brand -> (base price of a new mid-spec car in EUR, typical power in kW)
BRANDS: dict[str, tuple[float, float]] = {
    "Volkswagen": (34_000, 100),
    "BMW": (52_000, 150),
    "Mercedes-Benz": (55_000, 150),
    "Audi": (48_000, 140),
    "Opel": (27_000, 85),
    "Ford": (29_000, 90),
    "Skoda": (30_000, 95),
    "Toyota": (32_000, 95),
    "Renault": (25_000, 80),
    "Hyundai": (28_000, 90),
}
BRAND_WEIGHTS = np.array([0.20, 0.12, 0.12, 0.10, 0.10, 0.08, 0.09, 0.07, 0.06, 0.06])

BODY_TYPES = {"Hatchback": 0.92, "Sedan": 1.0, "Estate": 1.04, "SUV": 1.15, "Van": 0.95}
FUELS = {"Petrol": 1.0, "Diesel": 1.03, "Hybrid": 1.12, "Electric": 1.18}
FUEL_WEIGHTS = np.array([0.46, 0.30, 0.14, 0.10])
CITIES = {
    "München": 1.06,
    "Frankfurt am Main": 1.04,
    "Stuttgart": 1.03,
    "Hamburg": 1.02,
    "Köln": 1.0,
    "Berlin": 0.99,
    "Leipzig": 0.95,
}

# messy spellings that real listing platforms produce
BRAND_VARIANTS: dict[str, list[str]] = {
    "Volkswagen": ["VW", "vw", "volkswagen", "VOLKSWAGEN "],
    "Mercedes-Benz": ["Mercedes", "mercedes-benz", "Mercedes Benz"],
    "BMW": ["bmw", " BMW"],
    "Skoda": ["Škoda", "skoda"],
}

COLUMNS = [
    "listing_id",
    "brand",
    "body_type",
    "fuel_type",
    "transmission",
    "year",
    "mileage_km",
    "power_kw",
    "num_owners",
    "had_accident",
    "city",
    "price_eur",
]


def _price(
    base: np.ndarray,
    age: np.ndarray,
    mileage: np.ndarray,
    power_ratio: np.ndarray,
    multipliers: np.ndarray,
    accident: np.ndarray,
    owners: np.ndarray,
    noise: np.ndarray,
) -> np.ndarray:
    depreciation = np.exp(-0.11 * age)
    mileage_factor = np.exp(-0.0000022 * mileage)
    power_factor = power_ratio**0.55
    accident_factor = np.where(accident, 0.84, 1.0)
    owner_factor = 1.0 - 0.025 * (owners - 1)
    return (
        base
        * depreciation
        * mileage_factor
        * power_factor
        * multipliers
        * accident_factor
        * owner_factor
        * noise
    )


def generate_listings(n_rows: int, seed: int, reference_year: int = 2025) -> pd.DataFrame:
    """Return ``n_rows`` (plus ~1% duplicates) synthetic listings, deterministic for a seed."""
    rng = np.random.default_rng(seed)
    brand_names = list(BRANDS)
    brand = rng.choice(brand_names, size=n_rows, p=BRAND_WEIGHTS / BRAND_WEIGHTS.sum())
    base = np.array([BRANDS[b][0] for b in brand])
    typical_kw = np.array([BRANDS[b][1] for b in brand])

    body = rng.choice(list(BODY_TYPES), size=n_rows)
    fuel = rng.choice(list(FUELS), size=n_rows, p=FUEL_WEIGHTS)
    city = rng.choice(list(CITIES), size=n_rows)
    transmission = np.where(rng.random(n_rows) < 0.45 + 0.004 * (typical_kw - 100),
                            "Automatic", "Manual")
    # electric cars on the market are younger
    year = np.where(
        fuel == "Electric",
        rng.integers(reference_year - 8, reference_year + 1, n_rows),
        rng.integers(reference_year - 17, reference_year + 1, n_rows),
    )
    age = reference_year - year
    km_per_year = rng.gamma(shape=6.0, scale=2_300, size=n_rows)  # ~14k km/year on average
    mileage = np.clip(age * km_per_year + rng.normal(0, 3_000, n_rows), 5, None).round(-2)
    power = np.clip(typical_kw * rng.lognormal(0, 0.22, n_rows), 44, 450).round()
    owners = np.clip(1 + rng.poisson(age / 5.0), 1, 6)
    accident = rng.random(n_rows) < 0.04 + 0.01 * age
    multipliers = (
        np.array([BODY_TYPES[b] for b in body])
        * np.array([FUELS[f] for f in fuel])
        * np.array([CITIES[c] for c in city])
        * np.where(transmission == "Automatic", 1.05, 1.0)
    )
    noise = rng.lognormal(0, 0.12, n_rows)
    price = _price(base, age, mileage, power / typical_kw, multipliers, accident, owners, noise)

    df = pd.DataFrame(
        {
            "listing_id": np.arange(1, n_rows + 1),
            "brand": brand,
            "body_type": body,
            "fuel_type": fuel,
            "transmission": transmission,
            "year": year,
            "mileage_km": mileage,
            "power_kw": power,
            "num_owners": owners,
            "had_accident": accident,
            "city": city,
            "price_eur": np.round(price, -1),
        }
    )
    return _make_messy(df, rng)


def _make_messy(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    n = len(df)
    df = df.copy()
    df["mileage_km"] = df["mileage_km"].astype("float64")
    df["power_kw"] = df["power_kw"].astype("float64")

    # 1) inconsistent brand spelling (~15% of the affected brands)
    for canonical, variants in BRAND_VARIANTS.items():
        mask = (df["brand"] == canonical) & (rng.random(n) < 0.15)
        df.loc[mask, "brand"] = rng.choice(variants, size=int(mask.sum()))
    # 2) missing values
    df.loc[rng.random(n) < 0.03, "mileage_km"] = np.nan
    df.loc[rng.random(n) < 0.02, "power_kw"] = np.nan
    # 3) junk prices: "1 EUR" placeholder ads and fat-finger extra zeros
    junk = rng.choice(n, size=max(1, n // 200), replace=False)
    df.loc[junk[: len(junk) // 2], "price_eur"] = 1.0
    df.loc[junk[len(junk) // 2 :], "price_eur"] *= 100
    # 4) impossible mileage
    bad_km = rng.choice(n, size=max(1, n // 500), replace=False)
    df.loc[bad_km, "mileage_km"] = -df.loc[bad_km, "mileage_km"].fillna(1_000)
    # 5) duplicated listings (re-posted ads)
    dupes = df.sample(frac=0.01, random_state=int(rng.integers(0, 2**31 - 1)))
    df = pd.concat([df, dupes], ignore_index=True)
    return df.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1))).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--out", default="data/raw/listings.csv")
    args = parser.parse_args()

    params = load_params(args.params)
    df = generate_listings(params.generate.n_rows, params.seed, params.generate.reference_year)
    df.to_csv(ensure_parent(args.out), index=False)
    print(f"generate: wrote {len(df):,} rows to {args.out}")


if __name__ == "__main__":
    main()
