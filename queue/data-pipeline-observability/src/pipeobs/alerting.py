"""Turn check results into webhook notifications, without paging people to death.

The ``AlertManager`` keeps per-(pipeline, check) state so that:

* a new problem fires once,
* an ongoing problem is re-sent only after ``cooldown`` or on escalation WARN -> FAIL,
* a recovered check sends a single RESOLVED message.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Protocol

from pipeobs.models import CheckResult, Severity
from pipeobs.store import MetadataStore

EMOJI = {Severity.FAIL: ":red_circle:", Severity.WARN: ":large_yellow_circle:", Severity.OK: ":white_check_mark:"}


class Notifier(Protocol):
    def send(self, payload: dict[str, Any]) -> None: ...


def build_payload(result: CheckResult, event: str) -> dict[str, Any]:
    """Slack/Teams-compatible ``text`` plus structured fields for other consumers."""
    label = "RESOLVED" if event == "resolved" else result.status.value.upper()
    icon = EMOJI.get(Severity.OK if event == "resolved" else result.status, "")
    return {
        "text": f"{icon} [{label}] {result.pipeline} / {result.check}: {result.message}",
        "event": event,
        "pipeline": result.pipeline,
        "check": result.check,
        "status": result.status.value,
        "observed": result.observed,
        "evaluated_at": result.evaluated_at.isoformat(),
    }


class WebhookNotifier:
    """POST JSON to a webhook URL with retries and exponential backoff."""

    def __init__(self, url: str, timeout: float = 5.0, retries: int = 3, backoff_s: float = 0.5) -> None:
        self.url = url
        self.timeout = timeout
        self.retries = retries
        self.backoff_s = backoff_s

    def send(self, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        last_error: Exception | None = None
        for attempt in range(self.retries):
            req = urllib.request.Request(
                self.url, data=body, headers={"Content-Type": "application/json"}, method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    if 200 <= resp.status < 300:
                        return
            except urllib.error.HTTPError as exc:
                last_error = exc
                if 400 <= exc.code < 500 and exc.code != 429:
                    break  # client errors will not fix themselves
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = exc
            if attempt < self.retries - 1:
                time.sleep(self.backoff_s * 2**attempt)
        raise RuntimeError(f"webhook delivery failed after {self.retries} attempts: {last_error}")


@dataclass
class RecordingNotifier:
    """In-memory notifier for tests, dry runs and the offline demo."""

    payloads: list[dict[str, Any]] = field(default_factory=list)

    def send(self, payload: dict[str, Any]) -> None:
        self.payloads.append(payload)


@dataclass
class AlertOutcome:
    fired: list[CheckResult] = field(default_factory=list)
    resolved: list[CheckResult] = field(default_factory=list)
    suppressed: list[CheckResult] = field(default_factory=list)


_RANK = {Severity.OK: 0, Severity.WARN: 1, Severity.FAIL: 2}


class AlertManager:
    def __init__(self, store: MetadataStore, notifier: Notifier, cooldown: timedelta = timedelta(hours=24)) -> None:
        self.store = store
        self.notifier = notifier
        self.cooldown = cooldown

    def _emit(self, result: CheckResult, event: str, now: datetime) -> None:
        payload = build_payload(result, event)
        self.notifier.send(payload)
        self.store.log_alert(now, result.key, event, result.status, payload["text"])

    def process(self, results: list[CheckResult], now: datetime) -> AlertOutcome:
        outcome = AlertOutcome()
        for res in results:
            if res.status is Severity.SKIP:
                continue
            prev = self.store.get_alert_state(res.key)
            prev_alerting = prev is not None and prev.status.is_alert
            if res.status.is_alert:
                escalated = prev_alerting and _RANK[res.status] > _RANK[prev.status]  # type: ignore[union-attr]
                cooled = (
                    prev_alerting and prev.last_sent_at is not None and now - prev.last_sent_at >= self.cooldown  # type: ignore[union-attr]
                )
                if not prev_alerting or escalated or cooled:
                    self._emit(res, "firing", now)
                    self.store.set_alert_state(res.key, res.status, now)
                    outcome.fired.append(res)
                else:
                    self.store.set_alert_state(res.key, res.status, prev.last_sent_at)  # type: ignore[union-attr]
                    outcome.suppressed.append(res)
            elif prev_alerting:
                self._emit(res, "resolved", now)
                self.store.set_alert_state(res.key, Severity.OK, now)
                outcome.resolved.append(res)
            elif prev is None:
                self.store.set_alert_state(res.key, Severity.OK, None)
        return outcome
