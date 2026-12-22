import pytest

from perflab.bench import measure, result_fingerprint, time_query


def test_measure_counts_warmup_and_repeats():
    calls = []
    t = measure(lambda: calls.append(1), repeats=3, warmup=2)
    assert len(calls) == 5
    assert t.runs == 3
    assert t.min_ms <= t.median_ms <= t.max_ms


def test_measure_rejects_zero_repeats():
    with pytest.raises(ValueError):
        measure(lambda: None, repeats=0)


def test_time_query_returns_result(con):
    t, rows = time_query(con, "SELECT 41 + 1", repeats=2, warmup=0)
    assert rows == [(42,)]
    assert t.runs == 2


def test_fingerprint_ignores_order_and_float_noise():
    a = [("web", 1, 10.0000001), ("app", 2, 3.5)]
    b = [("app", 2, 3.4999999), ("web", 1, 10.0)]
    assert result_fingerprint(a) == result_fingerprint(b)
    assert result_fingerprint(a) != result_fingerprint([("web", 1, 10.5)])
