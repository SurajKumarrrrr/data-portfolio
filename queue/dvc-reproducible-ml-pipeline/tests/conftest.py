from __future__ import annotations

import pandas as pd
import pytest

from dvcml.features import add_derived_features
from dvcml.generate import generate_listings
from dvcml.params import Params
from dvcml.prepare import clean, split


@pytest.fixture(scope="session")
def params() -> Params:
    return Params.from_dict({"seed": 7, "generate": {"n_rows": 3000}})


@pytest.fixture(scope="session")
def raw(params: Params) -> pd.DataFrame:
    return generate_listings(params.generate.n_rows, params.seed, params.generate.reference_year)


@pytest.fixture(scope="session")
def train_test(raw: pd.DataFrame, params: Params) -> tuple[pd.DataFrame, pd.DataFrame]:
    cleaned, _ = clean(raw, params.prepare)
    featured = add_derived_features(cleaned, params.generate.reference_year)
    return split(featured, params.prepare.test_size, params.seed)
