from pathlib import Path

import pytest

from perflab import datagen, layouts
from perflab.experiments import LabConfig, connect, run_all

N_ROWS = 60_000


@pytest.fixture(scope="session")
def dataset() -> datagen.Dataset:
    return datagen.generate(N_ROWS, seed=7)


@pytest.fixture()
def con(dataset):
    c = connect(threads=2)
    layouts.register(c, dataset)
    yield c
    c.close()


@pytest.fixture(scope="session")
def lab_results(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("lab")
    return run_all(LabConfig(rows=N_ROWS, seed=7, data_dir=Path(root), repeats=1, threads=2))
