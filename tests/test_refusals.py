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
import unicodedata
from http.server import ThreadingHTTPServer

import pytest

from server.service import TOKENS_PER_BYTE, InferenceService, make_handler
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
        for t in (1e-320, 1e-30, 0.0099):
            code, _, raw = _post(port, {**OK, "temperature": t})
            assert code == 200 and json.loads(raw)["choices"][0]["text"] == greedy


def test_the_greedy_threshold_is_one_hundredth(m, monkeypatch):
    with _serve(m, engine="paged") as (svc, port):
        seen, real = [], svc._admit

        def admit(prompt, max_tokens, temperature, *a, **k):
            seen.append(temperature)
            return real(prompt, max_tokens, temperature, *a, **k)

        monkeypatch.setattr(svc, "_admit", admit)
        for t in (0.0099, 0.01, 0.7):
            assert _post(port, {**OK, "temperature": t})[0] == 200
        assert seen == [0.0, 0.01, 0.7]


@pytest.mark.parametrize("engine", ["paged", "spec_cont", "paged_fused_pp2"])
def test_a_block_the_state_keeps_for_itself_lowers_the_limit(m, engine):
    """A graphed engine holds one block of each pool (PagedState's init on
    CUDA): the longest request it serves is a block shorter. The engine's own
    answer, with no check before it, is the oracle where it has one."""
    with _serve(m, engine=engine) as (svc, _):
        eng = svc.engine
        states = getattr(eng, "states", None) or [eng.state]
        assert len(states) == (2 if engine == "paged_fused_pp2" else 1)
        for s in states:
            assert s.reserved_blocks == 0
            s.alloc.add_seq(-7, 1)
            s.reserved_blocks = 1
        cap = (states[0].alloc.num_blocks - 1) * BLOCK
        fits, over = "x" * (cap - 1), "x" * cap
        assert svc.refusal(fits, 1) is None
        assert f"at most {cap} tokens" in svc.refusal(over, 1)
        assert svc.generate(fits, 1, ignore_eos=True)["status"] == "done"
        if engine != "spec_cont":  # it has no answer: its thread would stop
            assert svc.generate(over, 1)["status"] == "rejected"


def test_no_unicode_form_lengthens_a_character_past_the_bound():
    chars = [chr(c) for c in range(0x110000) if not 0xD800 <= c < 0xE000]
    for form, most in (("NFC", 3), ("NFD", 3), ("NFKC", 11), ("NFKD", 11)):
        grow = (
            len(unicodedata.normalize(form, c).encode()) / len(c.encode())
            for c in chars
        )
        assert max(grow) == most <= TOKENS_PER_BYTE, form


@pytest.mark.parametrize("form, char", [("NFC", "\U0001d160"), ("NFKC", "\ufdfa")])
def test_the_bound_holds_for_a_real_tokenizer_at_its_worst(m, monkeypatch, form, char):
    """Byte-level BPE with no merges, so every normalized byte is a token."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
    tok.normalizer = getattr(normalizers, form)()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok)
    monkeypatch.setattr(m, "encode", lambda p: fast(p)["input_ids"])
    with _serve(m, engine="paged") as (svc, _):
        per_char = len(m.encode(char))
        assert per_char == len(unicodedata.normalize(form, char).encode())
        # fewer bytes than the pool has tokens, and still too long for it
        text = char * (CAP // per_char + 1)
        assert len(text.encode()) < CAP < len(m.encode(text))
        assert len(m.encode(text)) <= TOKENS_PER_BYTE * len(text.encode()) + 8
        assert "too long" in svc.refusal(text, 1)
        if form == "NFKC":  # 1,023 tokens: fits with max_tokens 1, to the token
            assert svc.refusal(char * 31, 1) is None
            # and not behind a start token, which has no byte in the prompt
            monkeypatch.setattr(m, "encode", lambda p: [0] + fast(p)["input_ids"])
            assert "too long" in svc.refusal(char * 31, 1)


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
        usage = {"stream": True, "stream_options": {"include_usage": True}}
        code, _, raw = _post(port, {**big, **usage})
        events = [x[6:] for x in raw.split("\n\n") if x]
        assert code == 200 and events[-1] == "[DONE]" and len(events) == 2
        err = json.loads(events[0])
        assert "rejected" in err["error"]["message"] and set(err) == {"error"}
