"""The Glue table (Terraform) and the ETL output must agree on the curated schema."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa

from datagen.generate import RAW_COLUMNS as GENERATOR_RAW_COLUMNS
from glue_jobs.clean_trips import CURATED_SCHEMA, RAW_COLUMNS

SCHEMA = json.loads((Path(__file__).resolve().parents[1] / "schemas" / "curated_trips.json").read_text())
GLUE_TO_ARROW = {"string": pa.string(), "double": pa.float64(), "timestamp": pa.timestamp("ms")}


def test_curated_columns_match_glue_schema():
    expected = [(c["name"], GLUE_TO_ARROW[c["type"]]) for c in SCHEMA["columns"]]
    actual = [(f.name, f.type) for f in CURATED_SCHEMA]
    assert actual == expected


def test_raw_columns_agree_everywhere():
    assert SCHEMA["raw_columns"] == RAW_COLUMNS == GENERATOR_RAW_COLUMNS


def test_every_column_documented():
    assert all(c["comment"] for c in SCHEMA["columns"])
