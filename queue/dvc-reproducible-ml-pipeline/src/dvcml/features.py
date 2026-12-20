"""Feature definitions shared by prepare, train and evaluate.

Keeping the column lists in one module means the train stage declares a dependency on
this file in dvc.yaml: editing a feature list invalidates the model, as it should.
"""

from __future__ import annotations

import pandas as pd

TARGET = "price_eur"
CATEGORICAL = ["brand", "body_type", "fuel_type", "transmission", "city"]
NUMERIC = ["age_years", "mileage_km", "km_per_year", "power_kw", "num_owners", "had_accident"]
FEATURES = CATEGORICAL + NUMERIC


def add_derived_features(df: pd.DataFrame, reference_year: int) -> pd.DataFrame:
    """Add age and yearly mileage. Missing mileage stays missing (imputed inside the model)."""
    out = df.copy()
    out["age_years"] = (reference_year - out["year"]).clip(lower=0)
    out["km_per_year"] = out["mileage_km"] / out["age_years"].clip(lower=1)
    out["had_accident"] = out["had_accident"].astype(int)
    return out
