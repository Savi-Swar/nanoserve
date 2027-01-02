"""A request the engine can never run is refused with a 400 before any
header goes out, over HTTP and against the real service on the tiny model.

Before this, a prompt too long for the KV pool came back as HTTP 200 with no
text, and a prompt the engine thread could not turn into tokens (empty, or
not valid Unicode) or a temperature it could not sample at raised inside
that thread, so every later request hung. Each case here is followed by an
ordinary request, which must still be answered.
"""

from __future__ import annotations

import contextlib
import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from server.service import MIN_TEMPERATURE, InferenceService, make_handler
from tests.tiny import tiny_runner

BLOCKS, BLOCK = 64, 16
CAP = BLOCKS * BLOCK  # tokens in the pool; the tiny tokenizer is one per byte
OK = {"prompt": "hi", "max_tokens": 4, "ignore_eos": True}
NAN, INF = float("nan"), float("inf")


@pytest.fixture(scope="module")
def m():
    return tiny_runner()


@contextlib.contextmanager
def _serve(m, **kw):
    svc = InferenceService(m, max_batch=4, num_blocks=BLOCKS, **kw)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield svc, httpd.server_address[1]
    finally:
        httpd.shutdown()
        svc.stop()


def _post(port, body, path="/v1/completions"):
    """(status, content type, body) of one request."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    try:
        c.request("POST", path, json.dumps(body))
        r = c.getresponse()
        return r.status, r.getheader("Content-Type"), r.read().decode()
    finally:
        c.close()


def _refused(port, body, path="/v1/completions") -> str:
    """The message of a 400 in OpenAI's error shape; the server still works."""
    code, ctype, raw = _post(port, body, path)
    assert (code, ctype) == (400, "application/json"), raw[:200]
    err = json.loads(raw)["error"]
    assert err["type"] == "invalid_request_error"
    code, _, raw = _post(port, OK)
    assert code == 200 and json.loads(raw)["usage"]["completion_tokens"] == 4
    return err["message"]


ENGINES = [
    {"engine": "paged"},
    {"engine": "paged", "prefix_cache": True},
    {"engine": "spec_cont"},
]


@pytest.mark.parametrize("kw", ENGINES, ids=lambda k: "-".join(map(str, k.values())))
@pytest.mark.parametrize("stream", [False, True])
def test_a_prompt_too_long_for_the_pool_is_a_400_that_says_so(m, kw, stream):
    with _serve(m, **kw) as (svc, port):
        msg = _refused(port, {"prompt": "x" * 3000, "max_tokens": 7, "stream": stream})
        assert "3000 tokens" in msg and "max_tokens is 7" in msg and str(CAP) in msg
        # refused at the door: never admitted, and not counted as overload
        assert svc.metrics.accepted == 1 and svc.metrics.shed == 0
        assert svc.engine.state.alloc.num_free == BLOCKS or kw.get("prefix_cache")


@pytest.mark.parametrize("kw", ENGINES, ids=lambda k: "-".join(map(str, k.values())))
def test_the_limit_is_the_engines_own(m, kw):
    """The longest request that fits is served in full; one token more is
    refused, from either side of the sum."""
    with _serve(m, **kw) as (_, port):
        fits = {"prompt": "x" * (CAP - 4), "max_tokens": 4, "ignore_eos": True}
        code, _, raw = _post(port, fits)
        out = json.loads(raw)
        assert code == 200 and out["usage"]["completion_tokens"] == 4
        assert out["choices"][0]["text"]
        _refused(port, {**fits, "prompt": "x" * (CAP - 3)})
        _refused(port, {**fits, "max_tokens": 5})
        _refused(port, {"prompt": "hi", "max_tokens": 10**30})


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "bad, says",
    [
        ({"prompt": ""}, "empty"),
        ({"prompt": "a \ud800 b"}, "Unicode"),
        ({"temperature": NAN}, "temperature"),
        ({"temperature": INF}, "temperature"),
    ],
    ids=["empty", "surrogate", "nan", "inf"],
)
def test_what_used_to_stop_the_engine_thread_is_a_400(m, bad, says, stream):
    with _serve(m, engine="paged") as (_, port):
        assert says in _refused(port, {**OK, "stream": stream, **bad})


def test_the_chat_and_native_endpoints_refuse_too(m):
    with _serve(m, engine="paged") as (_, port):
        chat = "/v1/chat/completions"
        for text, says in (("\ud800", "Unicode"), ("x" * 3000, "too long")):
            msgs = [{"role": "user", "content": text}]
            assert says in _refused(port, {"messages": msgs, "max_tokens": 4}, chat)
            for stream in (False, True):
                body = {"prompt": text, "max_tokens": 4, "stream": stream}
                assert says in _refused(port, body, "/generate")
        assert "empty" in _refused(port, {"prompt": ""}, "/generate")


def test_a_temperature_too_small_to_divide_by_decodes_greedily(m):
    with _serve(m, engine="paged") as (_, port):
        greedy = json.loads(_post(port, OK)[2])["choices"][0]["text"]
        for t in (1e-320, 1e-30, MIN_TEMPERATURE / 2):
            code, _, raw = _post(port, {**OK, "temperature": t})
            assert code == 200 and json.loads(raw)["choices"][0]["text"] == greedy


def test_a_short_prompt_is_not_tokenized_on_the_handlers_thread(m, monkeypatch):
    """The check must not add a second tokenization to every request: it only
    tokenizes a prompt whose byte length leaves room for doubt."""
    with _serve(m, engine="paged") as (svc, _):
        seen = []
        real = m.encode
        monkeypatch.setattr(m, "encode", lambda p: seen.append(p) or real(p))
        assert svc.refusal("hello", 16) is None and seen == []
        assert svc.refusal("x" * (CAP - 4), 4) is None and len(seen) == 1


def test_an_engine_without_a_pool_has_no_length_limit(m):
    with _serve(m, engine="continuous") as (svc, _):
        assert svc.refusal("x" * 100_000, 4) is None
        assert "empty" in svc.refusal("", 4)


def test_a_rejection_inside_the_engine_is_an_error_not_an_empty_answer(m, monkeypatch):
    """The engine can still reject after admission (an adapter unloaded in
    between): a 400, or an error event once the stream's 200 is out."""
    with _serve(m, engine="paged") as (svc, port):
        monkeypatch.setattr(svc, "refusal", lambda *_: None)
        big = {"prompt": "x" * 3000, "max_tokens": 4}
        assert "rejected" in _refused(port, big)
        assert "rejected" in _refused(port, big, "/generate")
        code, _, raw = _post(port, {**big, "stream": True})
        events = [x[6:] for x in raw.split("\n\n") if x]
        assert code == 200 and events[-1] == "[DONE]" and len(events) == 2
        err = json.loads(events[0])
        assert "rejected" in err["error"]["message"] and "choices" not in err
