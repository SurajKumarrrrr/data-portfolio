from pathlib import Path

import pytest

from pdbench.data import DatasetPaths, write_dataset


@pytest.fixture(scope="session")
def small_dataset(tmp_path_factory: pytest.TempPathFactory) -> DatasetPaths:
    """A 5,000-row dataset shared by all tests (generated once, offline)."""
    data_dir: Path = tmp_path_factory.mktemp("data")
    return write_dataset(5_000, data_dir, seed=7)
