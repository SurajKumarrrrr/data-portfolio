"""Cursor (keyset) pagination over the API."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from ingest.http_client import ApiClient


@dataclass(frozen=True)
class Page:
    records: list[dict[str, Any]]
    next_cursor: str | None


def iter_pages(
    client: ApiClient,
    path: str,
    *,
    params: dict[str, Any],
    start_cursor: str | None = None,
    max_pages: int = 100_000,
) -> Iterator[Page]:
    """Yield pages until the API stops returning ``next_cursor``.

    ``start_cursor`` lets a crashed run continue exactly where it stopped.
    ``max_pages`` is a safety net against an API that loops forever.
    """
    cursor = start_cursor
    for _ in range(max_pages):
        query = dict(params)
        if cursor:
            query["cursor"] = cursor
        body = client.get_json(path, params=query)
        page = Page(records=body.get("data", []), next_cursor=body.get("next_cursor"))
        yield page
        if not page.next_cursor:
            return
        if page.next_cursor == cursor:
            raise RuntimeError("API returned the same cursor twice; aborting to avoid a loop")
        cursor = page.next_cursor
    raise RuntimeError(f"exceeded max_pages={max_pages}")
