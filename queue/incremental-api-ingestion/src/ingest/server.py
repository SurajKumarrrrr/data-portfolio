"""Serve the fake API over real HTTP so the CLI can be pointed at a URL.

    python -m ingest.server --port 8000
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

from ingest.source_api import FakeOrdersAPI


def build_handler(api: FakeOrdersAPI) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 (http.server naming)
            request = httpx.Request("GET", f"http://local{self.path}")
            response = api.handle(request)
            body = response.content
            self.send_response(response.status_code)
            for key in ("Content-Type", "Retry-After"):
                if key in response.headers:
                    self.send_header(key, response.headers[key])
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the fake orders API")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--failure-rate", type=float, default=0.05)
    args = parser.parse_args(argv)
    api = FakeOrdersAPI(n_initial=args.rows, failure_rate=args.failure_rate, rate_limit_rate=0.02)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), build_handler(api))
    print(f"fake orders API on http://127.0.0.1:{args.port}/orders")
    server.serve_forever()


if __name__ == "__main__":
    main()
