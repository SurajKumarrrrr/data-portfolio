from __future__ import annotations

import httpx

from ingest.source_api import FakeOrdersAPI, decode_cursor, encode_cursor


def get(api: FakeOrdersAPI, **params) -> httpx.Response:
    return api.handle(httpx.Request("GET", "http://x/orders", params=params))


def test_deterministic_for_same_seed():
    assert FakeOrdersAPI(seed=1, n_initial=50).snapshot() == FakeOrdersAPI(
        seed=1, n_initial=50
    ).snapshot()


def test_cursor_roundtrip():
    ts, rid = decode_cursor(encode_cursor("2026-01-02T03:04:05Z", 17))
    assert rid == 17 and ts.isoformat() == "2026-01-02T03:04:05+00:00"


def test_pages_cover_all_rows_once(api):
    seen, cursor = [], None
    while True:
        params = {"limit": 50} | ({"cursor": cursor} if cursor else {})
        body = get(api, **params).json()
        seen += [r["id"] for r in body["data"]]
        cursor = body["next_cursor"]
        if not cursor:
            break
    assert sorted(seen) == sorted(api.records) and len(seen) == len(set(seen))


def test_updated_since_filters(api):
    body = get(api, updated_since="2026-01-20T00:00:00Z", limit=50).json()
    assert body["data"] and all(r["updated_at"] >= "2026-01-20T00:00:00Z" for r in body["data"])


def test_bad_limit_and_unknown_path(api):
    assert get(api, limit=0).status_code == 400
    assert get(api, limit=10_000).status_code == 400
    assert api.handle(httpx.Request("GET", "http://x/nope")).status_code == 404


def test_failure_injection_rates():
    api = FakeOrdersAPI(n_initial=10, failure_rate=0.3, rate_limit_rate=0.2)
    codes = [get(api, limit=5).status_code for _ in range(1000)]
    assert 150 < codes.count(429) < 250
    assert 250 < codes.count(503) < 350
    throttled = get(FakeOrdersAPI(n_initial=1, rate_limit_rate=1.0))
    assert throttled.status_code == 429 and throttled.headers["Retry-After"] == "1"


def test_advance_creates_and_updates(api):
    before = api.snapshot()
    api.advance(minutes=60, n_new=20, n_updates=30)
    after = api.snapshot()
    assert len(after) == len(before) + 20
    assert sum(1 for k in before if before[k] != after[k]) == 30


def test_late_arrivals_can_be_older_than_clock():
    api = FakeOrdersAPI(n_initial=10, late_arrival_rate=1.0)
    old_clock = api.clock
    api.advance(minutes=1, n_new=50, n_updates=0)
    assert api.late_events == 50
    assert any(r["updated_at"] < old_clock for r in api.records.values())
