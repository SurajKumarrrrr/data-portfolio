"""A deterministic, in-memory fake of a paginated "orders" REST API.

The fake behaves like many real SaaS APIs:

* ``GET /orders?updated_since=<iso>&limit=<n>&cursor=<opaque>``
* results ordered by ``(updated_at, id)`` with **keyset** (cursor) pagination
* transient failures (HTTP 503) and rate limiting (HTTP 429 + ``Retry-After``)
* optional *late-arriving* records: rows that become visible after the client has
  already moved its watermark past their ``updated_at`` (e.g. a slow upstream service
  or replication lag)

All randomness is seeded, so every run of the demo produces the same numbers.
The same handler is used in-process (``httpx.MockTransport``) and by ``ingest.server``.
"""

from __future__ import annotations

import base64
import json
import random
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import httpx

from ingest.timeutil import format_ts, parse_ts

STATUSES = ("created", "paid", "shipped", "delivered", "cancelled", "returned")
NEXT_STATUS = {
    "created": ("paid", "cancelled"),
    "paid": ("shipped", "cancelled"),
    "shipped": ("delivered",),
    "delivered": ("returned", "delivered"),
    "cancelled": ("cancelled",),
    "returned": ("returned",),
}


def encode_cursor(updated_at: str, record_id: int) -> str:
    raw = json.dumps({"ts": updated_at, "id": record_id}, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode()


def decode_cursor(cursor: str) -> tuple[datetime, int]:
    payload = json.loads(base64.urlsafe_b64decode(cursor.encode()))
    return parse_ts(payload["ts"]), int(payload["id"])


@dataclass
class FakeOrdersAPI:
    """In-memory orders API with failure injection. Use :meth:`handle` as an httpx handler."""

    seed: int = 42
    n_initial: int = 1000
    start: datetime = field(default_factory=lambda: datetime(2026, 1, 1, tzinfo=UTC))
    initial_span: timedelta = timedelta(days=30)
    max_page_size: int = 200
    failure_rate: float = 0.0
    rate_limit_rate: float = 0.0
    late_arrival_rate: float = 0.0
    max_lateness: timedelta = timedelta(minutes=10)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        self._fail_rng = random.Random(self.seed + 1)
        self.records: dict[int, dict] = {}
        self.request_count = 0
        self.error_count = 0
        self.late_events = 0
        self._next_id = 1
        for _ in range(self.n_initial):
            offset = self._rng.uniform(0, self.initial_span.total_seconds())
            self._create(self.start + timedelta(seconds=offset))
        self.clock = self.start + self.initial_span

    # ------------------------------------------------------------------ data generation
    def _create(self, ts: datetime) -> None:
        rid = self._next_id
        self._next_id += 1
        self.records[rid] = {
            "id": rid,
            "customer_id": self._rng.randint(1, 800),
            "amount": round(self._rng.lognormvariate(3.6, 0.7), 2),
            "status": "created",
            "updated_at": ts.replace(microsecond=0),
        }

    def _update(self, rid: int, ts: datetime) -> None:
        rec = self.records[rid]
        rec["status"] = self._rng.choice(NEXT_STATUS[rec["status"]])
        # updated_at never moves backwards for a single record
        rec["updated_at"] = max(ts.replace(microsecond=0), rec["updated_at"] + timedelta(seconds=1))

    def advance(self, minutes: int, n_new: int, n_updates: int) -> None:
        """Let ``minutes`` of business pass: create ``n_new`` orders and update ``n_updates``."""
        new_clock = self.clock + timedelta(minutes=minutes)
        window = (new_clock - self.clock).total_seconds()

        def event_ts() -> datetime:
            ts = self.clock + timedelta(seconds=self._rng.uniform(0, window))
            if self._rng.random() < self.late_arrival_rate:
                self.late_events += 1
                ts -= timedelta(seconds=self._rng.uniform(0, self.max_lateness.total_seconds()))
            return ts

        existing = list(self.records)
        for rid in self._rng.sample(existing, k=min(n_updates, len(existing))):
            self._update(rid, event_ts())
        for _ in range(n_new):
            self._create(event_ts())
        self.clock = new_clock

    # ------------------------------------------------------------------ HTTP handling
    def handle(self, request: httpx.Request) -> httpx.Response:
        """httpx-compatible request handler implementing ``GET /orders``."""
        self.request_count += 1
        if request.method != "GET" or request.url.path != "/orders":
            return httpx.Response(404, json={"error": "not found"})

        roll = self._fail_rng.random()
        if roll < self.rate_limit_rate:
            self.error_count += 1
            return httpx.Response(429, headers={"Retry-After": "1"}, json={"error": "rate limited"})
        if roll < self.rate_limit_rate + self.failure_rate:
            self.error_count += 1
            return httpx.Response(503, json={"error": "service unavailable"})

        params = request.url.params
        try:
            limit = int(params.get("limit", self.max_page_size))
            since = parse_ts(params["updated_since"]) if "updated_since" in params else None
            after = decode_cursor(params["cursor"]) if "cursor" in params else None
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            return httpx.Response(400, json={"error": f"bad request: {exc}"})
        if not 1 <= limit <= self.max_page_size:
            return httpx.Response(400, json={"error": f"limit must be 1..{self.max_page_size}"})

        rows = sorted(self.records.values(), key=lambda r: (r["updated_at"], r["id"]))
        if since is not None:
            rows = [r for r in rows if r["updated_at"] >= since]
        if after is not None:
            rows = [r for r in rows if (r["updated_at"], r["id"]) > after]

        page = rows[:limit]
        has_more = len(rows) > limit
        data = [{**r, "updated_at": format_ts(r["updated_at"])} for r in page]
        next_cursor = encode_cursor(data[-1]["updated_at"], data[-1]["id"]) if has_more else None
        return httpx.Response(200, json={"data": data, "next_cursor": next_cursor})

    def snapshot(self) -> dict[int, tuple[str, str, float]]:
        """Ground truth used for reconciliation: id -> (updated_at, status, amount)."""
        return {
            rid: (format_ts(r["updated_at"]), r["status"], r["amount"])
            for rid, r in self.records.items()
        }
