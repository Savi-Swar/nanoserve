import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from bench import soak


class _Fake(BaseHTTPRequestHandler):
    """A stand-in public endpoint: SSE chat, /healthz, and a crude limiter
    that refuses one-token requests past `allow` with 429 + Retry-After."""

    allow = 3
    seen_one_token = 0
    lock = threading.Lock()

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200 if self.path == "/healthz" else 404)
        self.end_headers()
        self.wfile.write(b"ok")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body["max_tokens"] == 1:
            with _Fake.lock:
                _Fake.seen_one_token += 1
                n = _Fake.seen_one_token
            if n > _Fake.allow:
                self.send_response(429)
                self.send_header("Retry-After", "7")
                self.end_headers()
                return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for tok in ("Hel", "lo"):
            chunk = {"choices": [{"delta": {"content": tok}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def url():
    _Fake.seen_one_token = 0
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_chat_stream_and_429(url):
    r = soak.chat(url, "hi", 8)
    assert r["code"] == 200 and r["tokens"] == 2 and r["error"] == ""
    assert r["ttft_s"] != "" and r["total_s"] >= r["ttft_s"]
    for _ in range(_Fake.allow):
        assert soak.chat(url, "hi", 1)["code"] == 200
    r = soak.chat(url, "hi", 1)
    assert r["code"] == 429 and r["error"] == "retry-after=7"


def test_connection_refused_is_a_failure():
    r = soak.chat("http://127.0.0.1:9", "hi", 8, timeout=2)
    assert r["code"] == 0 and r["error"]


def test_run_then_report_and_render(url, tmp_path):
    d = tmp_path / "soak"
    d.mkdir()
    n = soak.run(
        url,
        hours=0.0006,
        out_path=str(d / "leg-01.csv"),
        rate_per_min=300,
        burst=5,
        burst_every_min=0.01,
        health_every_s=0.5,
    )
    assert n > 5
    rep = soak.report(soak.load(str(d)))
    assert rep["legs"] == 1 and rep["rows"] == n
    assert rep["chat"]["n"] > 0 and rep["chat"]["availability_pct"] == 100.0
    assert rep["health"]["availability_pct"] == 100.0
    assert rep["burst"]["bursts"] >= 1 and rep["burst"]["with_429"] >= 1
    assert rep["burst"]["with_5xx_or_error"] == 0
    assert rep["failure_count"] == 0
    soak.main(["render", str(d), "--out", str(d), "--url", url])
    md = (d / "STATUS.md").read_text()
    assert "| chat (time to first token) |" in md and "None." in md


def _leg(path, rows):
    path.write_text(
        "utc_iso,leg,kind,code,ttft_s,total_s,tokens,error\n"
        + "".join(f"{t},{leg},{k},{c},0.1,0.5,2,{e}\n" for t, leg, k, c, e in rows)
    )


def test_report_coverage_gaps_and_failures(tmp_path):
    _leg(
        tmp_path / "leg-01.csv",
        [
            ("2026-12-05T00:00:00Z", 1, "chat", 200, ""),
            ("2026-12-05T00:02:00Z", 1, "health", 200, ""),
            ("2026-12-05T00:04:00Z", 1, "chat", 502, "Bad Gateway"),
        ],
    )
    _leg(
        tmp_path / "leg-02.csv",
        [
            ("2026-12-05T00:20:00Z", 2, "chat", 429, "retry-after=3"),
            ("2026-12-05T00:21:00Z", 2, "chat", 200, ""),
        ],
    )
    rep = soak.report(soak.load(str(tmp_path)))
    assert rep["legs"] == 2
    # 4 min in leg 1 + 1 min in leg 2; the 16 min between legs is a gap
    assert rep["covered_h"] == round(5 / 60, 2)
    assert rep["gaps"] == [
        {"from": "2026-12-05T00:04:00Z", "to": "2026-12-05T00:20:00Z", "min": 16.0}
    ]
    # a 429 under the steady load is a failure, not a pass
    assert rep["chat"]["n"] == 4 and rep["chat"]["ok"] == 2
    assert rep["failure_count"] == 2
    assert soak.report([])["covered_h"] == 0.0
