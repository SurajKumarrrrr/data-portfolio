from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from collineage import build_lineage, load_project
from collineage.graph import LineageGraph

ROOT = Path(__file__).resolve().parents[1]
WAREHOUSE = ROOT / "examples" / "warehouse"
CHANGES = ROOT / "examples" / "changes"

SOURCES = """
sources:
  raw:
    orders:
      id: INTEGER
      customer_id: INTEGER
      amount: DOUBLE
      status: VARCHAR
"""


@pytest.fixture(scope="session")
def warehouse_graph() -> LineageGraph:
    return LineageGraph(build_lineage(load_project(WAREHOUSE)))


@pytest.fixture
def make_project(tmp_path: Path) -> Callable[..., Path]:
    """Write a tiny project: ``make_project(stg="select ...", mart="select ...")``."""

    def _make(sources: str = SOURCES, root: Path | None = None, **models: str) -> Path:
        root = root or tmp_path / "project"
        (root / "models").mkdir(parents=True, exist_ok=True)
        (root / "sources.yml").write_text(sources)
        for name, sql in models.items():
            (root / "models" / f"{name}.sql").write_text(sql)
        return root

    return _make
