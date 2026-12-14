import json
import threading
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from conftest import T0
from pipeobs.alerting import AlertManager, RecordingNotifier, WebhookNotifier, build_payload
from pipeobs.models import CheckResult, Severity

H = timedelta(hours=1)


def result(status, at=T0, check="freshness"):
    return CheckResult("orders", check, status, f"msg {status}", at)


def test_fire_suppress_escalate_resolve(store):
    notifier = RecordingNotifier()
    mgr = AlertManager(store, notifier, cooldown=timedelta(hours=24))
    assert len(mgr.process([result(Severity.OK)], T0).fired) == 0
    assert len(mgr.process([result(Severity.WARN, T0 + H)], T0 + H).fired) == 1
    assert len(mgr.process([result(Severity.WARN, T0 + 2 * H)], T0 + 2 * H).suppressed) == 1
    assert len(mgr.process([result(Severity.FAIL, T0 + 3 * H)], T0 + 3 * H).fired) == 1  # escalation
    assert len(mgr.process([result(Severity.FAIL, T0 + 4 * H)], T0 + 4 * H).suppressed) == 1
    out = mgr.process([result(Severity.OK, T0 + 5 * H)], T0 + 5 * H)
    assert len(out.resolved) == 1
    assert [p["event"] for p in notifier.payloads] == ["firing", "firing", "resolved"]
    assert [e[2] for e in store.alert_log()] == ["firing", "firing", "resolved"]


def test_cooldown_resends_ongoing_problem(store):
    notifier = RecordingNotifier()
    mgr = AlertManager(store, notifier, cooldown=timedelta(hours=6))
    for h in range(0, 13):
        now = T0 + h * H
        mgr.process([result(Severity.FAIL, now)], now)
    assert len(notifier.payloads) == 3  # hours 0, 6, 12


def test_skip_is_ignored(store):
    notifier = RecordingNotifier()
    AlertManager(store, notifier).process([result(Severity.SKIP)], T0)
    assert notifier.payloads == [] and store.get_alert_state("orders:freshness") is None


def test_payload_is_slack_compatible():
    payload = build_payload(result(Severity.FAIL), "firing")
    assert payload["text"].startswith(":red_circle: [FAIL] orders / freshness")
    assert build_payload(result(Severity.OK), "resolved")["text"].startswith(":white_check_mark: [RESOLVED]")
    json.dumps(payload)


class _Handler(BaseHTTPRequestHandler):
    responses: list[int] = []
    received: list[dict] = []

    def do_POST(self):  # noqa: N802 - http.server API
        body = self.rfile.read(int(self.headers["Content-Length"]))
        code = self.responses.pop(0) if self.responses else 200
        if code == 200:
            self.received.append(json.loads(body))
        self.send_response(code)
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def webhook_server():
    _Handler.responses, _Handler.received = [], []
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/hook", _Handler
    server.shutdown()


def test_webhook_delivers_json(webhook_server):
    url, handler = webhook_server
    WebhookNotifier(url, backoff_s=0).send({"text": "hello"})
    assert handler.received == [{"text": "hello"}]


def test_webhook_retries_on_5xx(webhook_server):
    url, handler = webhook_server
    handler.responses = [500, 503]
    WebhookNotifier(url, retries=3, backoff_s=0).send({"text": "eventually"})
    assert handler.received == [{"text": "eventually"}]


def test_webhook_gives_up_on_4xx(webhook_server):
    url, handler = webhook_server
    handler.responses = [400, 200]
    with pytest.raises(RuntimeError, match="failed"):
        WebhookNotifier(url, retries=3, backoff_s=0).send({"text": "bad"})
    assert handler.received == []
