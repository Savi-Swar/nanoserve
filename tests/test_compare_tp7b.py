"""bench.compare's arms for the 7B row on two GPUs (docs/tp7b_vllm.md):
vllm_tp_nopc gets nanoserve_default_tp's KV pool, tensor parallel and no
prefix cache, and --save-texts keeps each timed request's text."""

from __future__ import annotations

import http.server
import json
import threading

from bench import compare


def _args(*extra):
    return compare.parse_args(
        ["--servers", "nanoserve_default_tp", "vllm_tp_nopc", *extra]
    )


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1]


def test_vllm_tp_nopc_has_nanoserves_kv_pool_tp_and_no_prefix_cache():
    for c in (8, 32):
        a = _args("--workload", "short", "--max-tokens", "128", "--tp", "2")
        v = compare.server_spec("vllm_tp_nopc", a, c)
        n = compare.server_spec("nanoserve_default_tp", a, c)
        blocks = compare.nanoserve_blocks(a, c)
        assert _flag(n.cmd, "--num-blocks") == str(blocks)
        assert _flag(v.cmd, "--num-gpu-blocks-override") == str(blocks)
        assert _flag(v.cmd, "--block-size") == "16"
        assert _flag(v.cmd, "--tensor-parallel-size") == "2"
        assert _flag(n.cmd, "--tp") == "2"
        assert _flag(v.cmd, "--max-num-seqs") == _flag(n.cmd, "--max-batch") == str(c)
        assert _flag(v.cmd, "--dtype") == "float16"
        assert _flag(v.cmd, "--generation-config") == "vllm"
        assert "--no-enable-prefix-caching" in v.cmd and "--prefix-cache" not in n.cmd
        assert v.name == f"vllm/cuda+tp2+kv{blocks}-nopc"
        assert v.request_extra == {"repetition_penalty": 1.0}
    # 128-token prompt room plus 128 tokens: 17 blocks a slot, 32 of slack
    assert compare.nanoserve_blocks(a, 32) == 17 * 32 + 32


def test_the_plain_vllm_arms_are_unchanged():
    a = _args()
    for which, name in (("vllm", "vllm/cuda"), ("vllm_ngram", "vllm/cuda+ngram")):
        spec = compare.server_spec(which, a, 8)
        assert spec.name == name
        for flag in (
            "--tensor-parallel-size",
            "--num-gpu-blocks-override",
            "--block-size",
        ):
            assert flag not in spec.cmd
    assert compare.vllm_spec(a, 1, prefix_cache=False).name == "vllm/cuda"


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for piece in ("Hello", ", ", "world"):
            obj = {"choices": [{"text": piece}]}
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
        usage = {"choices": [], "usage": {"completion_tokens": 3, "prompt_tokens": 2}}
        self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())

    def log_message(self, *a):
        pass


def test_save_texts_keeps_the_text_and_the_default_does_not():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_address[1]
        kept, _ = compare.closed_loop(port, "m", 2, 4, 3, 10.0, ["a", "b"], None, True)
        plain, _ = compare.closed_loop(port, "m", 2, 4, 3, 10.0, ["a", "b"])
    finally:
        srv.shutdown()
    assert [s.text for s in kept] == ["Hello, world"] * 4
    assert all(s.text is None for s in plain)
    assert kept[0].text_sha == plain[0].text_sha
    assert _args("--save-texts").save_texts and not _args().save_texts


def test_warmup_at_concurrency_sends_the_warmup_at_the_cells_concurrency(
    tmp_path, monkeypatch
):
    from tests.test_compare_settle import _harness

    def argv(name, *extra):
        return [
            "--servers",
            "nanoserve",
            "--concurrency",
            "4",
            "--runs",
            "1",
            "--warmup",
            "8",
            "--out",
            str(tmp_path / f"{name}.json"),
            "--md",
            str(tmp_path / f"{name}.md"),
            *extra,
        ]

    loops, _ = _harness(monkeypatch, [1000.0])
    assert compare.main(argv("one")) == 0
    # the warm-up first (8 requests), then the timed run, both at index 2
    assert [(a[2], a[3]) for a in loops][0] == (1, 8)
    loops.clear()
    assert compare.main(argv("at_c", "--warmup-at-concurrency")) == 0
    assert [(a[2], a[3]) for a in loops][0] == (4, 8)
    assert compare.parse_args([]).warmup_at_concurrency is False


def _traced(monkeypatch):
    """main() with fake servers; every closed_loop call is kept with its
    arguments and returns a sample naming the call, and summarize keeps the
    samples it is given."""
    from tests.test_compare_settle import _harness

    _harness(monkeypatch, [1000.0])
    calls, summarized = [], []

    def loop(*a, **k):
        calls.append((a, k))
        return [f"call{len(calls) - 1}"], 1.0

    def summ(r, samples, *a, **k):
        summarized.append(list(samples))
        zeros = {f: 0 for f in compare.RunResult.__dataclass_fields__}
        lists = {"foreign_cpu": [], "foreign_mem": [], "samples": []}
        return compare.RunResult(**zeros | lists | {"run": r, "gpu": None})

    monkeypatch.setattr(compare, "closed_loop", loop)
    monkeypatch.setattr(compare, "summarize", summ)
    return calls, summarized


def _argv7(tmp_path, *extra):
    # --warmup 5 differs from the timed runs' default_requests(4) == 8
    return [
        "--servers",
        "nanoserve",
        "--concurrency",
        "4",
        "--runs",
        "2",
        "--warmup",
        "5",
        "--out",
        str(tmp_path / "r.json"),
        "--md",
        str(tmp_path / "r.md"),
        *extra,
    ]


def test_the_warmup_runs_once_at_the_cells_concurrency_and_stays_out_of_the_runs(
    tmp_path, monkeypatch
):
    assert compare.default_requests(4) == 8
    calls, summarized = _traced(monkeypatch)
    assert compare.main(_argv7(tmp_path, "--warmup-at-concurrency")) == 0
    # the warm-up: 5 requests at concurrency 4; then two timed runs of 8
    assert [(a[2], a[3]) for a, _ in calls] == [(4, 5), (4, 8), (4, 8)]
    # each run is summarized from its own timed call alone
    assert summarized == [["call1"], ["call2"]]


def test_without_the_flag_the_warmup_is_serial(tmp_path, monkeypatch):
    calls, _ = _traced(monkeypatch)
    assert compare.main(_argv7(tmp_path)) == 0
    assert [(a[2], a[3]) for a, _ in calls] == [(1, 5), (4, 8), (4, 8)]


def _keeps(a, k):
    return bool(k.get("keep_text", a[8] if len(a) > 8 else False))


def test_save_texts_keeps_the_timed_texts_only(tmp_path, monkeypatch):
    calls, _ = _traced(monkeypatch)
    argv = _argv7(tmp_path, "--warmup-at-concurrency", "--save-texts")
    assert compare.main(argv) == 0
    assert [_keeps(a, k) for a, k in calls] == [False, True, True]
    calls.clear()
    assert compare.main(_argv7(tmp_path, "--warmup-at-concurrency")) == 0
    assert [_keeps(a, k) for a, k in calls] == [False, False, False]
