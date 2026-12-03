import itertools

import pytest

from pdbench.cli import main
from pdbench.report import geometric_mean, markdown_report, speedups, to_frame
from pdbench.runner import Measurement, run_benchmark, time_callable


def test_time_callable_counts_and_uses_clock():
    ticks = itertools.count(0.0, 0.5)
    calls = []
    timings, result = time_callable(lambda: calls.append(1) or len(calls), repeats=3,
                                    warmup=2, clock=lambda: next(ticks))
    assert len(calls) == 5          # 2 warm-up + 3 timed
    assert timings == [0.5, 0.5, 0.5]
    assert result == 5


def test_time_callable_rejects_zero_repeats():
    with pytest.raises(ValueError):
        time_callable(lambda: None, repeats=0)


def test_run_benchmark_subset_validates(small_dataset):
    ms = run_benchmark(small_dataset, repeats=1, warmup=0,
                       engines=["duckdb", "pandas"], tasks=["filter_groupby"])
    assert [m.engine for m in ms] == ["pandas", "duckdb"]   # reference runs first
    assert all(m.valid for m in ms)
    assert all(m.median_s > 0 for m in ms)


def test_run_benchmark_without_pandas_still_validates(small_dataset):
    ms = run_benchmark(small_dataset, repeats=1, warmup=0, engines=["polars"],
                       tasks=["top_n_orders"])
    assert len(ms) == 1 and ms[0].valid


def _m(engine, task, median, rows=1000):
    return Measurement(engine, task, rows, 3, median, median, median, True)


def test_speedups_and_report():
    ms = [_m("pandas", "filter_groupby", 1.0), _m("polars", "filter_groupby", 0.25),
          _m("pandas", "top_n_orders", 0.2), _m("polars", "top_n_orders", 0.4)]
    df = to_frame(ms)
    sp = speedups(df)
    assert sp.loc[(1000, "filter_groupby"), "polars"] == pytest.approx(4.0)
    assert sp.loc[(1000, "top_n_orders"), "polars"] == pytest.approx(0.5)
    md = markdown_report(df, {"python": "3.x"})
    assert "| filter_groupby | 1.00 s | 250.0 ms | 4.0x | polars | yes |" in md
    assert "polars 1.4x" in md     # geometric mean of 4.0 and 0.5


def test_geometric_mean():
    assert geometric_mean([2.0, 8.0]) == pytest.approx(4.0)
    assert geometric_mean([]) != geometric_mean([])  # nan


def test_cli_end_to_end(tmp_path):
    code = main(["--rows", "2000", "--repeats", "1", "--warmup", "0",
                 "--tasks", "filter_groupby,daily_rolling",
                 "--data-dir", str(tmp_path / "data"), "--out", str(tmp_path / "out")])
    assert code == 0
    report = (tmp_path / "out" / "REPORT.md").read_text()
    assert "2,000 order rows" in report and "daily_rolling" in report
    assert (tmp_path / "out" / "results.csv").exists()
