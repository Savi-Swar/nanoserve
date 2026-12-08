"""bench.compare's copy-heavy screen: the grounded-edit workload, the
speculative server variants on both sides, and the footer lines that decide
the verdict (best against best, draft acceptance, output agreement)."""

from __future__ import annotations

import json

from bench import compare, grounded_edit


def _args(*argv):
    return compare.parse_args(list(argv))


# --------------------------------------------------------------------------
# workload
# --------------------------------------------------------------------------
def test_grounded_edit_is_deterministic_and_alternates_kinds():
    a, b = grounded_edit.build(), grounded_edit.build()
    assert a == b
    assert len(a) == 32
    assert [p["kind"] for p in a[:4]] == ["code", "prose", "code", "prose"]
    assert compare.WORKLOADS["grounded-edit"] == [p["prompt"] for p in a]
    assert len(set(compare.WORKLOADS["grounded-edit"])) == 32


def test_grounded_edit_prompts_ask_for_a_copy_with_one_rename():
    for p in grounded_edit.build():
        assert p["passage"] in p["prompt"]
        assert p["old"] in p["passage"]
        assert p["new"] not in p["passage"]
        assert p["old"] != p["new"]
        # completion style: the prompt ends where the copy starts
        assert p["prompt"].endswith("```python\n" if p["kind"] == "code" else '"""\n')
        # long enough that a 256-token answer is all copy (~3.5 chars/token)
        assert 900 <= len(p["passage"]) <= 1700, len(p["passage"])


def test_grounded_edit_code_passages_are_valid_python():
    for p in grounded_edit.build():
        if p["kind"] == "code":
            compile(p["passage"], "<passage>", "exec")


def test_grounded_edit_sizes_kv_for_its_prompts():
    # PROMPT_TOKENS sizes nanoserve's block pool; the longest prompt must fit.
    # Measured with the Qwen2.5 tokenizer: 3.7 (code) to 4.6 (prose) chars
    # per token, longest prompt 368 tokens; chars/3.5 bounds it from above
    longest = max(len(p) for p in compare.WORKLOADS["grounded-edit"])
    assert longest / 3.5 <= compare.PROMPT_TOKENS["grounded-edit"]


# --------------------------------------------------------------------------
# server variants
# --------------------------------------------------------------------------
def test_nanoserve_spec_runs_the_spec_engine_with_lookup_flags():
    args = _args(
        "--workload",
        "grounded-edit",
        "--max-tokens",
        "256",
        "--engine",
        "paged_fused_graph_compiled",
        "--draft-lookup",
        "4",
        "--draft-k",
        "6",
    )
    plain = compare.nanoserve_spec(args, 4)
    spec = compare.nanoserve_spec(args, 4, speculative=True)
    assert plain.cmd[plain.cmd.index("--engine") + 1] == "paged_fused_graph_compiled"
    assert "--draft-lookup" not in plain.cmd
    assert spec.cmd[spec.cmd.index("--engine") + 1] == "spec_cont"
    assert spec.cmd[spec.cmd.index("--draft-lookup") + 1] == "4"
    assert spec.cmd[spec.cmd.index("--draft-k") + 1] == "6"
    assert spec.name == "nanoserve/spec_cont+lookup4+k6"
    # (512 prompt + 256 budget) / 16 rounded up, plus one, per row
    assert spec.cmd[spec.cmd.index("--num-blocks") + 1] == str(49 * 4 + 32)


def test_nanoserve_spec_leaves_engine_defaults_when_unset():
    spec = compare.nanoserve_spec(_args(), 1, speculative=True)
    assert "--draft-lookup" not in spec.cmd and "--draft-k" not in spec.cmd
    assert spec.name == "nanoserve/spec_cont"


def test_vllm_ngram_passes_the_speculative_config():
    args = _args("--servers", "vllm", "vllm_ngram")
    plain = compare.vllm_spec(args, 1)
    spec = compare.vllm_spec(args, 1, speculative=True)
    assert "--speculative-config" not in plain.cmd
    assert plain.name == "vllm/cuda"
    cfg = json.loads(spec.cmd[spec.cmd.index("--speculative-config") + 1])
    assert cfg["method"] == "ngram"
    assert cfg["num_speculative_tokens"] == 8
    assert cfg["prompt_lookup_max"] == 4
    assert spec.name == "vllm/cuda+ngram"
    # same base command otherwise
    assert spec.cmd[: len(plain.cmd)] == plain.cmd


def test_vllm_is_launched_with_its_own_sampling_defaults():
    # not the model's generation_config.json: Qwen2.5-*-Instruct ships a
    # repetition penalty there, which would stay on under temperature 0
    for kw in ({}, {"speculative": True}, {"prefix_cache": False}):
        cmd = compare.vllm_spec(_args("--servers", "vllm"), 1, **kw).cmd
        assert cmd[cmd.index("--generation-config") + 1] == "vllm"


def test_vllm_genconfig_is_the_old_launch_under_its_own_name():
    # the row that measures what the model's sampling defaults cost vLLM
    args = _args("--servers", "vllm", "vllm_genconfig")
    plain = compare.server_spec("vllm", args, 8)
    old = compare.server_spec("vllm_genconfig", args, 8)
    assert (plain.name, old.name) == ("vllm/cuda", "vllm/cuda+genconfig")
    i = old.cmd.index("--generation-config")
    assert old.cmd[i + 1] == "auto"  # vLLM's default: the model's file
    assert old.cmd[: i + 1] == plain.cmd[: i + 1]
    assert old.cmd[i + 2 :] == plain.cmd[i + 2 :]
    # vLLM stays the reference of the table
    assert compare.server_choice("vllm_genconfig") == "vllm_genconfig"


def test_vllm_requests_pin_the_penalty_except_on_the_genconfig_row():
    args = _args("--servers", "vllm", "vllm_genconfig", "vllm_ngram", "nanoserve")
    pinned = {"repetition_penalty": 1.0}
    for which in ("vllm", "vllm_ngram", "vllm_ngram_nopc"):
        assert compare.server_spec(which, args, 1).request_extra == pinned, which
    # the row that measures the model's defaults must not override them
    assert compare.server_spec("vllm_genconfig", args, 1).request_extra == {}
    assert compare.server_spec("nanoserve", args, 1).request_extra == {}


def test_one_request_adds_the_servers_extra_fields_to_the_body(monkeypatch):
    sent = []

    class Conn:
        def __init__(self, host, port, timeout):
            pass

        def request(self, method, path, body, headers):
            sent.append(json.loads(body))

        def getresponse(self):
            class Resp:
                status = 200

                def __iter__(self):
                    yield b'data: {"choices": [{"text": "hi", "finish_reason": "length"}]}\n'
                    yield b"data: [DONE]\n"

            return Resp()

        def close(self):
            pass

    monkeypatch.setattr(compare.http.client, "HTTPConnection", Conn)
    s = compare.one_request(1, "m", "p", 4, 0, 0, 1.0, {"repetition_penalty": 1.0})
    assert s.error is None and s.completion_tokens == 1
    compare.one_request(1, "m", "p", 4, 0, 0, 1.0)
    samples, _ = compare.closed_loop(1, "m", 1, 2, 4, 1.0, ["p"], {"top_k": 0})
    assert len(samples) == 2
    assert sent[0]["repetition_penalty"] == 1.0 and sent[0]["temperature"] == 0.0
    assert "repetition_penalty" not in sent[1]
    assert [b.get("top_k") for b in sent[2:]] == [0, 0]


def test_best_vs_best_never_picks_the_genconfig_row():
    cells = [
        _cell("vllm/cuda", [60, 62]),
        _cell("vllm/cuda+genconfig", [90, 92]),
        _cell("nanoserve/paged_fused_graph_compiled", [50, 51]),
    ]
    assert compare.best_vs_best(cells) == [
        "Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled "
        "/ vllm/cuda = 83% of mean tokens/s."
    ]
    # alone, it is no reference at all
    assert compare.best_vs_best(cells[1:]) == []
    # its own row is read against the reference like any other
    assert "149%" in compare.render_table(cells, "vllm/cuda")  # 91 over 61


# --------------------------------------------------------------------------
# speculation counters
# --------------------------------------------------------------------------
VLLM_METRICS = """# HELP vllm:spec_decode_num_drafts_total Number of spec decoding drafts.
# TYPE vllm:spec_decode_num_drafts_total counter
vllm:spec_decode_num_drafts_total{engine="0",model_name="Qwen/Qwen2.5-1.5B-Instruct"} 120.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="Qwen/Qwen2.5-1.5B-Instruct"} 960.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="Qwen/Qwen2.5-1.5B-Instruct"} 700.0
vllm:spec_decode_num_accepted_tokens_created{engine="0"} 1.7e9
vllm:num_requests_running{engine="0"} 0.0
"""

NANO_METRICS = """# TYPE nanoserve_spec_forwards_total counter
nanoserve_spec_forwards_total 50
nanoserve_spec_draft_tokens_total 400
nanoserve_spec_accepted_tokens_total 300
nanoserve_output_tokens_total 512
"""


def test_parse_spec_counters_keeps_only_speculation_series():
    v = compare.parse_spec_counters(VLLM_METRICS)
    assert v == {
        "vllm:spec_decode_num_drafts_total": 120.0,
        "vllm:spec_decode_num_draft_tokens_total": 960.0,
        "vllm:spec_decode_num_accepted_tokens_total": 700.0,
    }
    n = compare.parse_spec_counters(NANO_METRICS)
    assert n["nanoserve_spec_accepted_tokens_total"] == 300.0
    assert "nanoserve_output_tokens_total" not in n
    assert compare.parse_spec_counters("nanoserve_output_tokens_total 5\n") == {}


def test_parse_spec_counters_sums_label_sets():
    text = (
        'vllm:spec_decode_num_draft_tokens_total{engine="0"} 10\n'
        'vllm:spec_decode_num_draft_tokens_total{engine="1"} 5\n'
    )
    assert compare.parse_spec_counters(text) == {
        "vllm:spec_decode_num_draft_tokens_total": 15.0
    }


def test_counter_delta_is_the_timed_runs_only():
    before = {"a_total": 10.0}
    after = {"a_total": 25.0, "b_total": 3.0}
    assert compare.counter_delta(before, after) == {"a_total": 15.0, "b_total": 3.0}


# --------------------------------------------------------------------------
# footer: best against best, acceptance, agreement
# --------------------------------------------------------------------------
def _run(tps, shas=(), tokens=1024):
    samples = [
        {"prompt_id": i, "text_sha": sha, "error": None} for i, sha in enumerate(shas)
    ]
    return compare.RunResult(
        run=0,
        wall=10.0,
        load_1m_before=1.0,
        load_1m_after=1.0,
        foreign_cpu=[],
        foreign_mem=[],
        swap_used_mb=0.0,
        mem_available_mb=4096.0,
        requests=len(samples),
        errors=0,
        completion_tokens=tokens,
        tokens_per_s=tps,
        ttft_p50_ms=50.0,
        ttft_p99_ms=60.0,
        tpot_p50_ms=10.0,
        samples=samples,
    )


def _cell(name, tps, c=1, shas=(), spec=None):
    runs = [_run(t, shas) for t in tps]
    return compare.Cell(name, c, 8, runs, ["x"], None, spec)


def test_best_vs_best_compares_fastest_rows_of_each_side():
    cells = [
        _cell("vllm/cuda", [60, 62]),
        _cell("vllm/cuda+ngram", [200, 210]),
        _cell("nanoserve/paged_fused_graph_compiled", [50, 51]),
        _cell("nanoserve/spec_cont", [150, 160]),
    ]
    lines = compare.best_vs_best(cells)
    assert lines == [
        "Best against best, concurrency 1: nanoserve/spec_cont / vllm/cuda+ngram "
        "= 76% of mean tokens/s."
    ]
    # the per-row verdict column still uses the default vLLM as reference
    assert "254%" in compare.render_table(cells, "vllm/cuda")


def test_best_vs_best_marks_overlap_and_skips_one_sided_concurrency():
    cells = [
        _cell("vllm/cuda+ngram", [100, 120]),
        _cell("nanoserve/spec_cont", [110, 130]),
        _cell("nanoserve/spec_cont", [10], c=4),
    ]
    assert compare.best_vs_best(cells) == [
        "Best against best, concurrency 1: nanoserve/spec_cont / vllm/cuda+ngram "
        "= 109% (within noise) of mean tokens/s."
    ]


def test_spec_lines_report_acceptance_and_share_of_output():
    nano = _cell(
        "nanoserve/spec_cont",
        [100],
        spec={
            "nanoserve_spec_draft_tokens_total": 400.0,
            "nanoserve_spec_accepted_tokens_total": 300.0,
        },
    )
    vllm = _cell(
        "vllm/cuda+ngram",
        [100],
        spec={
            "vllm:spec_decode_num_draft_tokens_total": 960.0,
            "vllm:spec_decode_num_accepted_tokens_total": 512.0,
        },
    )
    lines = compare.spec_lines([nano, vllm, _cell("vllm/cuda", [50])])
    assert lines == [
        "Speculation, nanoserve/spec_cont concurrency 1: 300 of 400 drafted tokens "
        "accepted (75.0%); 29.3% of the 1024 output tokens came from accepted drafts.",
        "Speculation, vllm/cuda+ngram concurrency 1: 512 of 960 drafted tokens "
        "accepted (53.3%); 50.0% of the 1024 output tokens came from accepted drafts.",
    ]


def test_agreement_counts_prompts_identical_in_every_run():
    a = _cell("nanoserve/x", [1, 1], shas=("h0", "h1", "h2"))
    b = _cell("nanoserve/spec_cont", [1], shas=("h0", "zz", "h2"))
    assert compare.agreement(a, b) == (2, 3)
    # a server that answered one prompt two ways agrees with nobody on it
    a.runs[1].samples[0]["text_sha"] = "other"
    assert compare.agreement(a, b) == (1, 3)


def test_agreement_lines_pair_every_server_per_concurrency():
    cells = [
        _cell("vllm/cuda", [1], shas=("a", "b")),
        _cell("nanoserve/x", [1], shas=("a", "c")),
        _cell("nanoserve/spec_cont", [1], shas=("a", "c")),
        _cell("vllm/cuda", [1], c=4),  # no hashes recorded: left out
    ]
    assert compare.agreement_lines(cells) == [
        "Output agreement, concurrency 1 (prompts with identical text in every run): "
        "vllm/cuda vs nanoserve/x 1/2; vllm/cuda vs nanoserve/spec_cont 1/2; "
        "nanoserve/x vs nanoserve/spec_cont 2/2."
    ]


def test_parse_args_accepts_the_screen_command():
    a = _args(
        "--workload",
        "grounded-edit",
        "--servers",
        "vllm",
        "vllm_ngram",
        "nanoserve",
        "nanoserve_spec",
        "--concurrency",
        "1",
        "4",
    )
    assert a.servers == ["vllm", "vllm_ngram", "nanoserve", "nanoserve_spec"]
    assert a.spec_engine == "spec_cont"
    assert json.loads(a.vllm_spec_config)["method"] == "ngram"


# --------------------------------------------------------------------------
# two lookup policies in one session, and results that survive a cutoff
# --------------------------------------------------------------------------
def test_nanoserve_spec_at_policy_overrides_the_lookup_for_that_server_only():
    import pytest

    args = _args(
        "--servers",
        "vllm_ngram",
        "nanoserve_spec@longest2-4",
        "nanoserve_spec@recent3",
        "--spec-engine",
        "spec_graph",
    )
    a = compare.server_spec("nanoserve_spec@longest2-4", args, 1)
    b = compare.server_spec("nanoserve_spec@recent3", args, 1)
    plain = compare.server_spec("nanoserve_spec", args, 1)
    assert a.cmd[a.cmd.index("--spec-lookup") + 1] == "longest2-4"
    assert b.cmd[b.cmd.index("--spec-lookup") + 1] == "recent3"
    assert "--spec-lookup" not in plain.cmd
    # distinct names, so the two cells stay apart in the table
    assert a.name == "nanoserve/spec_graph+longest2-4"
    assert b.name == "nanoserve/spec_graph+recent3"
    assert args.spec_lookup is None  # the override does not leak
    for bad in ("nanoserve@recent3", "nanoserve_spec@sideways3", "vlm"):
        with pytest.raises(SystemExit):
            _args("--servers", bad)


def test_result_is_written_after_every_run(tmp_path, monkeypatch):
    """A run cut off partway (a Kaggle quota stop) keeps every finished run:
    main writes the JSON after each timed run, marked incomplete."""
    import pytest

    out = tmp_path / "r.json"
    seen = []

    class FakeServer:
        def __init__(self, spec, log):
            self.info, self.spec = {}, spec

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def spec_counters(self):
            return {}

    calls = {"n": 0}

    def fake_loop(*a, **k):
        calls["n"] += 1
        if calls["n"] == 4:  # the 2nd server's 2nd run never finishes
            raise KeyboardInterrupt
        return [], 1.0

    def fake_summarize(r, *a):
        return compare.RunResult(
            **{f: 0 for f in compare.RunResult.__dataclass_fields__} | {"run": r}
        )

    monkeypatch.setattr(compare, "Server", FakeServer)
    monkeypatch.setattr(compare, "closed_loop", fake_loop)
    monkeypatch.setattr(compare, "summarize", fake_summarize)
    monkeypatch.setattr(compare, "preflight", lambda a: None)
    monkeypatch.setattr(compare, "gpu_state", lambda: None)
    monkeypatch.setattr(compare, "wait_quiet", lambda *a: seen.append(a))
    argv = [
        "--servers",
        "nanoserve_spec@recent3",
        "nanoserve_spec@longest2-4",
        "--concurrency",
        "1",
        "--runs",
        "2",
        "--warmup",
        "0",
        "--out",
        str(out),
        "--md",
        str(tmp_path / "r.md"),
    ]
    with pytest.raises(KeyboardInterrupt):
        compare.main(argv)
    got = json.loads(out.read_text())
    assert got["complete"] is False
    assert [(c["server"], len(c["runs"])) for c in got["cells"]] == [
        ("nanoserve/spec_cont+recent3", 2),
        ("nanoserve/spec_cont+longest2-4", 1),
    ]


def test_main_sends_and_records_each_servers_extra_fields(tmp_path, monkeypatch):
    """Through main(), warmup and timed requests alike: every request to the
    plain vLLM row carries the penalty pin and the result file says so; the
    +genconfig row sends none and records none. A file that says "pinned"
    while no request carried the pin is the mislabel this guards."""
    out = tmp_path / "r.json"
    sent = []  # (server, body)
    current = {}

    class FakeServer:
        def __init__(self, spec, log):
            self.info, self.spec = {}, spec

        def __enter__(self):
            current["name"] = self.spec.name
            return self

        def __exit__(self, *a):
            return False

        def spec_counters(self):
            return {}

    class Conn:
        def __init__(self, host, port, timeout):
            pass

        def request(self, method, path, body, headers):
            sent.append((current["name"], json.loads(body)))

        def getresponse(self):
            class Resp:
                status = 200

                def __iter__(self):
                    yield b'data: {"choices": [{"text": "hi", "finish_reason": "length"}]}\n'
                    yield b"data: [DONE]\n"

            return Resp()

        def close(self):
            pass

    monkeypatch.setattr(compare, "Server", FakeServer)
    monkeypatch.setattr(compare.http.client, "HTTPConnection", Conn)
    monkeypatch.setattr(compare, "preflight", lambda a: None)
    monkeypatch.setattr(compare, "gpu_state", lambda: None)
    monkeypatch.setattr(compare, "wait_quiet", lambda *a: None)
    argv = [
        "--servers",
        "vllm",
        "vllm_genconfig",
        "--concurrency",
        "1",
        "--runs",
        "1",
        "--requests",
        "2",
        "--warmup",
        "1",
        "--out",
        str(out),
        "--md",
        str(tmp_path / "r.md"),
    ]
    assert compare.main(argv) == 0
    by = {}
    for name, body in sent:
        by.setdefault(name, []).append(body)
    assert sorted(by) == ["vllm/cuda", "vllm/cuda+genconfig"]
    assert len(by["vllm/cuda"]) == 3  # one warmup, two timed
    assert all(b.get("repetition_penalty") == 1.0 for b in by["vllm/cuda"])
    assert len(by["vllm/cuda+genconfig"]) == 3
    assert not any("repetition_penalty" in b for b in by["vllm/cuda+genconfig"])
    got = {
        c["server"]: c["request_extra"] for c in json.loads(out.read_text())["cells"]
    }
    assert got == {
        "vllm/cuda": {"repetition_penalty": 1.0},
        "vllm/cuda+genconfig": {},
    }
