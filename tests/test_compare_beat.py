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
