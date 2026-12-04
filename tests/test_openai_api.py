"""The OpenAI-compatible surface, tested against a stub service (no model).

Covers the shapes the benchmark harness and OpenAI clients depend on:
/v1/models, /v1/completions (JSON and SSE with usage + [DONE]),
/v1/chat/completions (role in the first delta), finish_reason, 503 on shed,
and that the native /generate still works.
"""

from __future__ import annotations

import http.client
import json
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

from server.request import Request, SamplingParams
from server.service import _Stream, finish_reason, make_handler


class _StubModel:
    model_name = "stub/model"

    class tokenizer:  # mimics the HF tokenizer attribute
        @staticmethod
        def apply_chat_template(messages, tokenize=False, add_generation_prompt=True):
            return "<chat>" + "|".join(m["content"] for m in messages) + "</chat>"

    def decode_text(self, ids):
        return "".join(chr(ord("a") + (i % 26)) for i in ids)


class _StubService:
    """Enough of InferenceService for the handler: scripted outputs, a shed
    switch, and a token stream that feeds pieces like the engine would."""

    def __init__(self):
        self.m = _StubModel()
        self.draining = False
        self.shed = False
        self._ctr = 0
        self.metrics = type("M", (), {"start": time.perf_counter()})()
        self.last = None

    def prometheus(self):
        return "nanoserve_up 1\n"

    def chat_prompt(self, messages):
        return self.m.tokenizer.apply_chat_template(messages)

    def _req(self, prompt, max_tokens, temperature, ignore_eos, n_out):
        self._ctr += 1
        r = Request(
            self._ctr,
            prompt,
            SamplingParams(
                max_tokens=max_tokens, temperature=temperature, ignore_eos=ignore_eos
            ),
        )
        r.prompt_len = len(prompt.split())
        r.output_tokens = list(range(n_out))
        r.status = "done"
        self.last = r
        return r

    def generate(self, prompt, max_tokens=64, temperature=0.0, ignore_eos=False, **kw):
        self.last_kw = kw
        if self.shed:
            return None
        n_out = max_tokens if ignore_eos else min(max_tokens, 3)
        r = self._req(prompt, max_tokens, temperature, ignore_eos, n_out)
        return {
            "text": self.m.decode_text(r.output_tokens),
            "tokens": r.num_output,
            "prompt_tokens": r.prompt_len,
            "cached_tokens": 7,
            "status": r.status,
            "finish_reason": finish_reason(r),
            "ttft_ms": 1.0,
        }

    def begin_stream(
        self, prompt, max_tokens=64, temperature=0.0, ignore_eos=False, **kw
    ):
        self.last_kw = kw
        if self.shed:
            return None, None
        n_out = max_tokens if ignore_eos else min(max_tokens, 3)
        r = self._req(prompt, max_tokens, temperature, ignore_eos, n_out)
        st = _Stream(16)
        st.req = r
        for i in r.output_tokens:
            st.q.put(self.m.decode_text([i]))
        st.done.set()
        return r.id, st

    def stream_tokens(self, rid, st):
        while not st.q.empty():
            yield st.q.get()

    def cancel(self, rid):
        pass

    def masker_for(self, schema):
        from server.constrained import JsonAutomaton

        JsonAutomaton(schema)  # raises SchemaError like the real one
        return "masker"


@pytest.fixture
def server():
    svc = _StubService()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc))
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield svc, httpd.server_address[1]
    httpd.shutdown()


def _post(port, path, body):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def _sse(port, path, body):
    status, data = _post(port, path, body)
    assert status == 200
    events = []
    for line in data.decode().splitlines():
        if line.startswith("data:"):
            payload = line[5:].strip()
            events.append(payload if payload == "[DONE]" else json.loads(payload))
    return events


def test_models_lists_the_loaded_model(server):
    _, port = server
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("GET", "/v1/models")
    r = c.getresponse()
    body = json.loads(r.read())
    assert r.status == 200
    assert body["object"] == "list"
    assert body["data"][0]["id"] == "stub/model"


def test_completion_json_shape_and_usage(server):
    svc, port = server
    status, data = _post(
        port,
        "/v1/completions",
        {"prompt": "one two three", "max_tokens": 5, "ignore_eos": True},
    )
    body = json.loads(data)
    assert status == 200
    assert body["object"] == "text_completion"
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["choices"][0]["text"] == "abcde"
    assert body["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 5,
        "prompt_tokens_details": {"cached_tokens": 7},
        "total_tokens": 8,
    }
    assert svc.last.sampling.ignore_eos is True


def test_completion_stops_on_eos_reports_stop(server):
    _, port = server
    _, data = _post(port, "/v1/completions", {"prompt": "p", "max_tokens": 10})
    assert json.loads(data)["choices"][0]["finish_reason"] == "stop"


def test_completion_stream_has_pieces_usage_and_done(server):
    _, port = server
    events = _sse(
        port,
        "/v1/completions",
        {
            "prompt": "a b",
            "max_tokens": 4,
            "stream": True,
            "ignore_eos": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    pieces = [
        c["choices"][0]["text"]
        for c in chunks
        if c["choices"][0]["finish_reason"] is None
    ]
    assert "".join(pieces) == "abcd"
    last = chunks[-1]
    assert last["choices"][0]["finish_reason"] == "length"
    assert last["usage"]["completion_tokens"] == 4
    assert last["usage"]["prompt_tokens"] == 2


def test_completion_stream_without_usage_option_omits_usage(server):
    _, port = server
    events = _sse(
        port, "/v1/completions", {"prompt": "a", "max_tokens": 2, "stream": True}
    )
    assert "usage" not in events[-2]


def test_chat_uses_template_and_first_delta_carries_role(server):
    svc, port = server
    status, data = _post(
        port,
        "/v1/chat/completions",
        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3},
    )
    body = json.loads(data)
    assert status == 200
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "abc"}
    assert svc.last.prompt == "<chat>hi</chat>"

    events = _sse(
        port,
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 3,
            "stream": True,
        },
    )
    deltas = [e["choices"][0]["delta"] for e in events[:-1]]
    assert deltas[0] == {"role": "assistant", "content": "a"}
    assert deltas[1] == {"content": "b"}
    assert events[0]["object"] == "chat.completion.chunk"


def test_bad_requests_are_400(server):
    _, port = server
    status, data = _post(port, "/v1/chat/completions", {"messages": []})
    assert (
        status == 400 and json.loads(data)["error"]["type"] == "invalid_request_error"
    )
    status, _ = _post(port, "/v1/completions", {"prompt": ["a", "b"]})
    assert status == 400
    status, _ = _post(port, "/v1/completions", {"prompt": "x", "max_tokens": 0})
    assert status == 400


def test_overload_is_503(server):
    svc, port = server
    svc.shed = True
    status, data = _post(port, "/v1/completions", {"prompt": "x"})
    assert status == 503
    assert json.loads(data)["error"]["type"] == "server_error"


def test_native_generate_still_works(server):
    _, port = server
    status, data = _post(port, "/generate", {"prompt": "x y", "max_tokens": 2})
    body = json.loads(data)
    assert status == 200
    assert body["text"] == "ab" and body["tokens"] == 2


def test_finish_reason():
    r = Request(0, "p", SamplingParams(max_tokens=3))
    r.output_tokens = [1, 2, 3]
    r.status = "done"
    assert finish_reason(r) == "length"
    r.output_tokens = [1]
    assert finish_reason(r) == "stop"
    r.status = "cancelled"
    assert finish_reason(r) is None


def test_sampling_and_stop_parameters_are_passed_through(server):
    svc, port = server
    status, _ = _post(
        port,
        "/v1/completions",
        {"prompt": "p", "max_tokens": 2, "top_p": 0.9, "stop": "\n"},
    )
    assert status == 200
    kw = {k: v for k, v in svc.last_kw.items() if k not in ("adapter", "trace")}
    assert svc.last_kw["adapter"] is None and len(svc.last_kw["trace"][0]) == 32
    assert kw == {
        "top_p": 0.9,
        "stop": ["\n"],
        "stop_token_ids": [],
        "schema": None,
    }
    status, _ = _post(
        port,
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["###", "END"],
            "stop_token_ids": [151645],
            "stream": True,
        },
    )
    assert status == 200
    kw = {k: v for k, v in svc.last_kw.items() if k not in ("adapter", "trace")}
    assert kw == {
        "top_p": 1.0,
        "stop": ["###", "END"],
        "stop_token_ids": [151645],
        "schema": None,
    }


def test_unsupported_or_invalid_parameters_are_400(server):
    _, port = server
    bad = [
        {"n": 2},
        {"best_of": 3},
        {"logprobs": 5},
        {"top_logprobs": 1},
        {"echo": True},
        {"presence_penalty": 0.5},
        {"frequency_penalty": 1},
        {"logit_bias": {"50256": -100}},
        {"top_p": 0},
        {"top_p": 1.5},
        {"stop": ["a", "b", "c", "d", "e"]},
        {"stop": [1]},
        {"stop_token_ids": ["x"]},
        {"stop_token_ids": [True]},
    ]
    for extra in bad:
        status, data = _post(port, "/v1/completions", {"prompt": "p", **extra})
        assert status == 400, (extra, data)
        assert json.loads(data)["error"]["type"] == "invalid_request_error"
    # the harmless ones are accepted: n=1, seed, null logprobs, zero penalties
    status, _ = _post(
        port,
        "/v1/completions",
        {
            "prompt": "p",
            "n": 1,
            "seed": 7,
            "logprobs": None,
            "presence_penalty": 0,
            "frequency_penalty": 0.0,
            "stop": "",
        },
    )
    assert status == 200


def test_finish_reason_is_stop_when_a_stop_sequence_cut_the_output():
    r = Request(1, "p", SamplingParams(max_tokens=3))
    r.output_tokens = [1, 2, 3]
    r.status = "done"
    assert finish_reason(r) == "length"
    r.stop_hit = True
    assert finish_reason(r) == "stop"


def test_response_format_json_schema_is_compiled_and_passed(server):
    svc, port = server
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    status, _ = _post(
        port,
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "x", "schema": schema},
            },
        },
    )
    assert status == 200
    assert svc.last_kw["schema"] == schema
    for rf in (
        {"type": "json_object"},
        {"type": "json_schema"},
        {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}},
        {"type": "json_schema", "json_schema": {"schema": {"type": "weird"}}},
        "json",
    ):
        status, data = _post(
            port, "/v1/completions", {"prompt": "p", "response_format": rf}
        )
        assert status == 400, (rf, data)
    status, _ = _post(
        port, "/v1/completions", {"prompt": "p", "response_format": {"type": "text"}}
    )
    assert status == 200


def test_traceparent_is_joined_and_echoed(server):
    svc, port = server
    tid, parent = "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7"
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request(
        "POST",
        "/v1/completions",
        json.dumps({"prompt": "p", "max_tokens": 2}),
        {"Content-Type": "application/json", "traceparent": f"00-{tid}-{parent}-01"},
    )
    r = c.getresponse()
    r.read()
    echo = r.getheader("traceparent")
    assert r.status == 200 and echo.startswith(f"00-{tid}-") and echo.endswith("-01")
    span = echo.split("-")[2]
    assert span != parent and svc.last_kw["trace"] == (tid, span)
    # a malformed header starts a fresh trace instead of failing the request
    c.request(
        "POST",
        "/v1/completions",
        json.dumps({"prompt": "p", "max_tokens": 2}),
        {"Content-Type": "application/json", "traceparent": "00-zz-yy-01"},
    )
    r = c.getresponse()
    r.read()
    assert r.status == 200 and tid not in r.getheader("traceparent")
    # GET on the same keep-alive connection carries no stale trace header
    c.request("GET", "/v1/models")
    r = c.getresponse()
    r.read()
    assert r.getheader("traceparent") is None
    c.close()
