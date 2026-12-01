from __future__ import annotations

import random

import httpx
import pytest

from ingest.http_client import (
    ApiClient,
    ApiError,
    RetriesExhausted,
    RetryPolicy,
    parse_retry_after,
)


def scripted(responses):
    """Transport that returns the given responses (or raises exceptions) in order."""
    it = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        item = next(it)
        if isinstance(item, Exception):
            raise item
        return item

    return httpx.MockTransport(handler)


def client_for(responses, sleeps, attempts=4):
    return ApiClient(
        "http://t",
        transport=scripted(responses),
        policy=RetryPolicy(max_attempts=attempts, base_delay=1.0),
        sleep=sleeps.append,
    )


def test_retries_then_succeeds_and_honours_retry_after():
    sleeps: list[float] = []
    c = client_for(
        [
            httpx.Response(503),
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.ConnectError("boom"),
            httpx.Response(200, json={"ok": True}),
        ],
        sleeps,
    )
    assert c.get_json("/x") == {"ok": True}
    assert len(sleeps) == 3 and sleeps[1] == 7.0
    assert c.stats["retries"] == 3 and c.stats["transport_errors"] == 1


def test_non_retryable_error_raises_immediately():
    sleeps: list[float] = []
    c = client_for([httpx.Response(401, text="unauthorized")], sleeps)
    with pytest.raises(ApiError) as exc:
        c.get_json("/x")
    assert exc.value.status_code == 401 and sleeps == []


def test_gives_up_after_max_attempts():
    sleeps: list[float] = []
    c = client_for([httpx.Response(500)] * 4, sleeps, attempts=4)
    with pytest.raises(RetriesExhausted):
        c.get_json("/x")
    assert len(sleeps) == 3  # no sleep after the final attempt


def test_backoff_is_bounded_full_jitter():
    policy = RetryPolicy(base_delay=0.5, max_delay=4.0)
    rng = random.Random(1)
    for attempt in range(1, 10):
        cap = min(4.0, 0.5 * 2 ** (attempt - 1))
        assert all(0 <= policy.backoff(attempt, rng) <= cap for _ in range(50))


@pytest.mark.parametrize(
    ("value", "expected"), [("3", 3.0), ("999", 30.0), ("-1", 0.0), ("soon", None), (None, None)]
)
def test_parse_retry_after(value, expected):
    assert parse_retry_after(value, max_delay=30.0) == expected
