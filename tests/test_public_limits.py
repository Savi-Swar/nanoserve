"""`serve.py --public`: the limits a public endpoint enforces before any
model work. Unit tests on the buckets with a fake clock, then the HTTP
handler over the stub service from test_openai_api."""

from __future__ import annotations

import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from server.public_limits import PublicLimits, client_id
from server.service import make_handler
from tests.test_openai_api import _StubService


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_client_bucket_allows_a_burst_then_the_rate():
    clk = Clock()
    lim = PublicLimits(per_client_per_min=3, global_per_min=100, clock=clk)
    assert [lim.admit("a") for _ in range(3)] == [0, 0, 0]
    wait = lim.admit("a")
    assert wait == pytest.approx(20.0)  # 3/min: one token every 20 s
    assert lim.admit("b") == 0  # other clients are unaffected
    clk.t = 20.0
    assert lim.admit("a") == 0


def test_global_bucket_caps_all_clients_and_refusals_spend_nothing():
    clk = Clock()
    lim = PublicLimits(per_client_per_min=10, global_per_min=2, clock=clk)
    assert lim.admit("a") == 0 and lim.admit("b") == 0
    assert lim.admit("c") > 0  # global empty
    clk.t = 30.0  # one global token back
    assert lim.admit("c") == 0  # c's refused request did not spend c's token


def test_client_id_trusts_forwarded_for_only_from_loopback():
    assert client_id("127.0.0.1", "203.0.113.9, 10.0.0.1") == "203.0.113.9"
    assert client_id("198.51.100.4", "203.0.113.9") == "198.51.100.4"
    assert client_id("127.0.0.1", None) == "127.0.0.1"


@pytest.fixture
def public():
    svc = _StubService()
    lim = PublicLimits(max_body_bytes=512, max_tokens_cap=32, per_client_per_min=3)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc, lim))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1]
    httpd.shutdown()


def _post(port, body, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    c.request(
        "POST",
        "/v1/completions",
        raw,
        {"Content-Type": "application/json", **(headers or {})},
    )
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, r.getheader("Retry-After"), data


def test_public_mode_enforces_size_tokens_eos_and_rate(public):
    ok = {"prompt": "hi", "max_tokens": 8}
    assert _post(public, ok)[0] == 200
    assert _post(public, {"prompt": "x" * 600, "max_tokens": 8})[0] == 413
    status, _, data = _post(public, {"prompt": "hi", "max_tokens": 33})
    assert status == 400 and b"capped at 32" in data
    assert (
        _post(public, {"prompt": "hi", "max_tokens": 8, "ignore_eos": True})[0] == 400
    )
    # 413 is refused before the rate limiter; the 400s each spent a token,
    # so this client (3/min) is now out
    status, retry, _ = _post(public, ok)
    assert status == 429 and int(retry) >= 1
    # a different client behind the tunnel still gets through
    assert _post(public, ok, {"X-Forwarded-For": "203.0.113.9"})[0] == 200


def test_no_limits_without_public_mode():
    svc = _StubService()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        port = httpd.server_address[1]
        for _ in range(5):
            assert _post(port, {"prompt": "hi", "max_tokens": 200})[0] == 200
    finally:
        httpd.shutdown()
