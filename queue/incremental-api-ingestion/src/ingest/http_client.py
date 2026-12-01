"""HTTP client with bounded retries, exponential backoff with full jitter and Retry-After."""

from __future__ import annotations

import logging
import random
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

log = logging.getLogger(__name__)

RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class ApiError(RuntimeError):
    """Raised for non-retryable HTTP errors (e.g. 400, 401, 404)."""

    def __init__(self, status_code: int, body: str) -> None:
        super().__init__(f"HTTP {status_code}: {body[:200]}")
        self.status_code = status_code


class RetriesExhausted(RuntimeError):
    """Raised when a request still fails after ``max_attempts``."""


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 6
    base_delay: float = 0.5
    max_delay: float = 30.0

    def backoff(self, attempt: int, rng: random.Random) -> float:
        """Full-jitter backoff: uniform(0, min(max_delay, base * 2**(attempt-1)))."""
        cap = min(self.max_delay, self.base_delay * 2 ** (attempt - 1))
        return rng.uniform(0, cap)


def parse_retry_after(value: str | None, max_delay: float) -> float | None:
    """Parse a ``Retry-After`` header given in seconds. HTTP-dates are ignored (rare in APIs)."""
    if value is None:
        return None
    try:
        return min(max(float(value), 0.0), max_delay)
    except ValueError:
        return None


class ApiClient:
    """Thin wrapper around :class:`httpx.Client` that retries transient failures.

    ``sleep`` and ``rng`` are injectable so tests (and the offline demo) run instantly
    and deterministically.
    """

    def __init__(
        self,
        base_url: str,
        *,
        transport: httpx.BaseTransport | None = None,
        policy: RetryPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
        timeout: float = 10.0,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._client = httpx.Client(
            base_url=base_url, transport=transport, timeout=timeout, headers=headers
        )
        self.policy = policy or RetryPolicy()
        self._sleep = sleep
        self._rng = rng or random.Random(0)
        self.stats: Counter[str] = Counter()

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> ApiClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def get_json(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        last_error = ""
        for attempt in range(1, self.policy.max_attempts + 1):
            self.stats["requests"] += 1
            retry_after: float | None = None
            try:
                resp = self._client.get(path, params=params)
            except httpx.TransportError as exc:
                self.stats["transport_errors"] += 1
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code not in RETRYABLE_STATUS:
                    raise ApiError(resp.status_code, resp.text)
                self.stats[f"http_{resp.status_code}"] += 1
                last_error = f"HTTP {resp.status_code}"
                retry_after = parse_retry_after(
                    resp.headers.get("Retry-After"), self.policy.max_delay
                )

            if attempt == self.policy.max_attempts:
                break
            delay = (
                retry_after
                if retry_after is not None
                else self.policy.backoff(attempt, self._rng)
            )
            self.stats["retries"] += 1
            self.stats["sleep_ms"] += round(delay * 1000)
            log.warning("attempt %d failed (%s); retrying in %.2fs", attempt, last_error, delay)
            self._sleep(delay)
        raise RetriesExhausted(
            f"GET {path} failed after {self.policy.max_attempts} attempts: {last_error}"
        )
