"""The captured prefill as the graphed engines' default
(docs/gprefill_default.md): the switch, which engines take the default, the
gate's rules, the comparison server, the repro parts and the scorer."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
VAR = "NANOSERVE_GRAPH_PREFILL"


# --- the switch ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "default", "want"),
    [
        (None, True, True),
        (None, False, False),
        ("", True, True),
        ("", False, False),
        ("0", True, False),
        ("1", False, True),
        ("1", True, True),
        ("0", False, False),
    ],
)
def test_the_variable_overrides_and_unset_takes_the_engines_default(
    monkeypatch, value, default, want
):
    from server.paged_exec import graph_prefill_enabled

    if value is None:
        monkeypatch.delenv(VAR, raising=False)
    else:
        monkeypatch.setenv(VAR, value)
    assert graph_prefill_enabled(default) is want


def _state_kwargs(monkeypatch, engine_name):
    """The keyword arguments an engine builds its PagedBatchState with."""
    from server import paged_exec
    from server.engine import ENGINES
    from tests.tiny import tiny_runner

    seen = {}

    class Stop(Exception):
        pass

    def fake(model, **kw):
        seen.update(kw)
        raise Stop

    monkeypatch.setattr(paged_exec, "PagedBatchState", fake)
    with pytest.raises(Stop):
        ENGINES[engine_name](tiny_runner(), max_batch=2, num_blocks=16)
    return seen


@pytest.mark.parametrize(
    ("engine", "default"),
    [
        ("paged_fused_graph", True),
        ("paged_fused_graph_compiled", True),
        ("paged_fused", False),
        ("paged", False),
        ("paged_fused_cpp", False),
    ],
)
def test_only_the_graphed_engines_take_the_default(monkeypatch, engine, default):
    kw = _state_kwargs(monkeypatch, engine)
    assert kw.get("graph_prefill_default", False) is default


def test_spec_graph_and_the_pipeline_keep_it_opt_in():
    src = (ROOT / "server" / "spec_graph.py").read_text()
    assert "graph_prefill_default" not in src
    eng = (ROOT / "server" / "engine.py").read_text()
    assert eng.count("graph_prefill_default=True") == 1


def test_the_state_asks_with_its_default_where_it_builds_the_capture():
    src = (ROOT / "server" / "paged_exec.py").read_text()
    assert "graph_prefill_mode(graph_prefill_default)" in src
    assert 'capture=gp_mode == "capture"' in src
    assert "graph_prefill_enabled()" not in src


# --- the gate -----------------------------------------------------------------


def _fake_once(results):
    calls = []

    def once(runner, eng_cls, prompts, max_batch, max_tokens):
        import os

        calls.append(os.environ.get(VAR))
        return results[len(calls) - 1]

    return once, calls


def _run(tokens_off, tokens_on, gp_off=False, gp_on=True, replays_on=3, n=4):
    return (
        {"tokens": tokens_off, "graph_prefill": gp_off, "replays": 0},
        {"tokens": tokens_on, "graph_prefill": gp_on, "replays": replays_on},
    )


def _cell(monkeypatch, *results, max_tokens=16):
    from bench import gprefill_gate as g

    once, calls = _fake_once(list(results))
    monkeypatch.setattr(g, "gate_once", once)
    cell = g.gate_cell(None, None, [[1, 2]] * 4, 2, max_tokens)
    return cell, calls


def _toks(max_tokens=16, n=4):
    from bench.gprefill_gate import gate_lengths

    return [[7] * k for k in gate_lengths(n, max_tokens)]


def test_a_cell_passes_when_tokens_match_and_the_default_replayed(monkeypatch):
    monkeypatch.setenv(VAR, "1")
    cell, calls = _cell(monkeypatch, *_run(_toks(), _toks()))
    assert cell["pass"] and cell["rows_token_exact"] == 4
    # off first with the variable at 0, then unset; put back afterwards
    assert calls == ["0", None]
    import os

    assert os.environ[VAR] == "1"


@pytest.mark.parametrize(
    "broken",
    ["one_token", "short_row", "off_has_prefill", "default_has_none", "no_replay"],
)
def test_each_rule_fails_the_cell(monkeypatch, broken):
    off, on = _toks(), _toks()
    kw = {}
    if broken == "one_token":
        on[2] = on[2][:-1] + [8]
    elif broken == "short_row":
        on[1] = on[1][:-1]
        off[1] = off[1][:-1]
    elif broken == "off_has_prefill":
        kw["gp_off"] = True
    elif broken == "default_has_none":
        kw["gp_on"] = False
    else:
        kw["replays_on"] = 0
    cell, _ = _cell(monkeypatch, *_run(off, on, **kw))
    assert not cell["pass"]
    if broken == "one_token":
        assert cell["first_divergence"] == {"row": 2, "at": len(on[2]) - 1}


def test_on_the_cpu_the_gate_runs_and_fails_for_want_of_a_capture():
    """The real engines on the tiny model: both builds decode eagerly (no
    CUDA graphs off CUDA), tokens match, and the cell fails because the
    default built no captured prefill."""
    from bench.gprefill_gate import gate_cell
    from server.engine import ENGINES
    from tests.tiny import tiny_runner

    r = tiny_runner()
    prompts = [r.encode(p) for p in ("hello there", "a b c", "xyz", "the end")]
    cell = gate_cell(r, ENGINES["paged_fused_graph"], prompts, 2, 8)
    assert cell["rows_token_exact"] == 4 and cell["rows_full_length"] == 4
    assert cell["graph_prefill_default"] is False and cell["pass"] is False


# --- the comparison server ----------------------------------------------------


def test_the_eager_server_is_the_default_with_the_variable_at_0():
    from bench import compare

    a = compare.parse_args(
        ["--servers", "nanoserve_default", "nanoserve_default_eager",
         "--engine", "paged_fused_graph_compiled", "--workload", "short"]
    )  # fmt: skip
    d = compare.server_spec("nanoserve_default", a, 8)
    e = compare.server_spec("nanoserve_default_eager", a, 8)
    assert VAR not in d.env and e.env[VAR] == "0"
    assert e.name == d.name + "+eagerprefill"
    assert e.cmd == d.cmd
    assert {k: v for k, v in e.env.items() if k != VAR} == d.env


# --- the repro parts and the wrapper ------------------------------------------


def _repro(parts, tmp_path):
    code = f"""
import importlib.util, json
s = importlib.util.spec_from_file_location('r', {str(ROOT / "scripts" / "repro_t4.py")!r})
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
compares, profiles = [], []
m.shutil.which = lambda name: "/usr/bin/" + name
m.sh = lambda cmd, *a, **k: 0
m.compare = lambda *a: compares.append(list(a)) or 0
m.profile = lambda *a, **k: profiles.append(list(a)) or 0
m.cleanup = lambda: None
assert m.main() == 0
print(json.dumps({{"compares": compares, "profiles": profiles}}))
"""
    env = {
        "NANOSERVE_PARTS": parts,
        "NANOSERVE_OUT": str(tmp_path / "o"),
        "PATH": "/usr/bin:/bin",
    }
    got = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert got.returncode == 0, got.stderr
    return json.loads(got.stdout.strip().splitlines()[-1])


def test_the_parts_run_the_gate_then_the_three_servers_in_two_orders(tmp_path):
    res = _repro("gp_gate,short_gp", tmp_path)
    ((name, cmd),) = res["profiles"]
    assert name == "gp_gate"
    assert "-m bench.gprefill_gate " in cmd and "--max-tokens 128" in cmd
    assert cmd.endswith("/gp_gate.json")
    short = "--workload short --concurrency 1 8 32 --runs 3"
    engine = "paged_fused_graph_compiled"
    # no environment: the engine's default is what the part measures
    assert res["compares"] == [
        ["short_gp_vllm_first", "vllm nanoserve_default nanoserve_default_eager", engine, short],
        ["short_gp_nanoserve_first", "nanoserve_default_eager nanoserve_default vllm", engine, short],
    ]  # fmt: skip


def _wrapper():
    spec = importlib.util.spec_from_file_location(
        "t4_gprefill_default", ROOT / "scripts" / "t4_gprefill_default.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_wrapper_unsets_both_switches_and_runs_the_parts():
    w = _wrapper()
    # the session runs the second prediction's gate (docs/gprefill_default_2.md)
    assert w.PARTS == "gp_gate2,short_gp" and w.GATE == "gp_gate2"
    assert set(w.UNSET) == {VAR, "NANOSERVE_FUSED_ATTN"}
    assert w.ENV["NANOSERVE_COMPARE_CAP_S"] == "2400"
    assert w.MODEL == "Qwen/Qwen2.5-1.5B-Instruct"


# --- the scorer ---------------------------------------------------------------


def _session(tmp_path, *, ttft=(26.5, 26.0, 39.5), tps=(68.2, 66.6, 66.2),
             tpot=(14.5, 14.85, 14.86), gate_pass=True, buckets=[[1, 24]]):  # fmt: skip
    """A fake session directory: two compare files with the three servers
    (vllm, default, eager, the order of ARMS) at concurrency 1, 8 and 32,
    the gate, the setup."""
    from bench import gprefill_default_summary as gs

    d = tmp_path / "s"
    d.mkdir()
    (d / "setup.result.json").write_text(json.dumps({"sha": "abc123def", "dirty": ""}))
    cells = [
        {"engine": e, "max_batch": b, "pass": gate_pass}
        for e in ("paged_fused_graph", "paged_fused_graph_compiled")
        for b in (1, 8, 32)
    ]
    (d / "gp_gate.json").write_text(
        json.dumps({"variable_unset": True, "all_pass": gate_pass, "cells": cells})
    )
    (d / "gp_gate.result.json").write_text(json.dumps({"rc": 0}))
    for o in gs.ORDERS:
        out = []
        for c in gs.CONCURRENCY:
            scale = {1: 1, 8: 7.4, 32: 21}[c]
            for (n, server), t, s, p in zip(gs.ARMS.items(), ttft, tps, tpot):
                info = {"fused_attn": "1" if n != "vllm" else None,
                        "graph_prefill": buckets if n == "default" else None}  # fmt: skip
                runs = [
                    {
                        "tokens_per_s": s * scale * (1 + k / 1000),
                        "ttft_p50_ms": t,
                        "tpot_p50_ms": p,
                        "errors": 0,
                        "outputs": [{"prompt": i, "text": f"t{i}"} for i in range(8)],
                    }  # fmt: skip
                    for k in range(3)
                ]
                out.append({"server": server, "concurrency": c, "runs": runs,
                            "server_info": info})  # fmt: skip
        env = {"git": "abc123d", "git_dirty": False, "vllm": "0.34.0",
               "gpu": "Tesla T4", "nanoserve_env": {}}  # fmt: skip
        (d / f"short_gp_{o}.json").write_text(
            json.dumps({"cells": out, "environment": env, "complete": True})
        )
        (d / f"short_gp_{o}.result.json").write_text(json.dumps({"rc": 0}))
    return d


def test_the_scorer_on_a_session_that_hits(tmp_path):
    from bench import gprefill_default_summary as gs

    s = gs.summarize(str(_session(tmp_path)), vllm_1214_path=None)
    items = s["items"]
    assert items["1"]["hit"] and items["2"]["hit"]
    assert items["3"]["got"]["1"] == [pytest.approx(-13.5)] * 2 and items["3"]["hit"]
    assert items["4"]["hit"] and items["6"]["hit"] and items["7"]["hit"]
    assert s["scoreboard"]["ttft_c1"]["met"] and s["decision"]["default"] == "stays"


def test_the_scorer_takes_the_default_off_when_the_gate_fails(tmp_path):
    from bench import gprefill_default_summary as gs

    s = gs.summarize(str(_session(tmp_path, gate_pass=False)), vllm_1214_path=None)
    assert not s["items"]["2"]["hit"]
    assert s["decision"] == {"default": "off", "why": "the gate did not pass"}


def test_the_scorer_takes_the_default_off_when_its_first_token_is_later(tmp_path):
    from bench import gprefill_default_summary as gs

    d = _session(tmp_path, ttft=(26.5, 40.0, 39.5))
    s = gs.summarize(str(d), vllm_1214_path=None)
    assert s["decision"]["default"] == "off" and not s["items"]["3"]["hit"]


def test_a_default_without_buckets_is_not_a_valid_run(tmp_path):
    from bench import gprefill_default_summary as gs

    s = gs.summarize(str(_session(tmp_path, buckets=None)), vllm_1214_path=None)
    assert not s["items"]["1"]["hit"]


def test_vllm_is_set_beside_the_fused_default_sessions(tmp_path):
    from bench import gprefill_default_summary as gs

    got = gs._vllm_1214(str(ROOT / gs.VLLM_1214))
    assert set(got) == {"1", "8", "32"} and set(got["8"]) == set(gs.ORDERS)
    assert 400 < got["8"]["vllm_first"] < 600


# --- the prediction doc and the scorer's bands ---------------------------------


def _doc():
    return " ".join((ROOT / "docs" / "gprefill_default.md").read_text().split())


def _rng(band, fmt="{:.0f}"):
    lo, hi = band
    s = lambda x: ("−" if x < 0 else ("+" if x > 0 else "")) + fmt.format(abs(x))  # noqa: E731
    return s(lo), s(hi)


def test_the_bands_in_the_doc_are_the_scorers():
    from bench import gprefill_default_summary as gs

    d = _doc()
    lo, hi = _rng(gs.PRED_TTFT_DELTA_C1_MS)
    assert f"concurrency 1, default minus eager: {lo} to {hi.lstrip('+')} ms" in d
    lo, hi = _rng(gs.PRED_TTFT_DELTA_C8_MS)
    assert f"concurrency 8, default minus eager: {lo} to {hi.lstrip('+')} ms" in d
    assert (
        "default over vLLM: {:.2f} to {:.2f}.".format(*gs.PRED_TTFT_C1_OVER_VLLM) in d
    )
    t = gs.PRED_TPOT_DELTA_MS
    assert t[8] == t[32]
    assert (
        "default minus eager: {} to {} ms at concurrency 1, {} to {} ms at 8 and at 32".format(
            *_rng(t[1], "{:.1f}"), *_rng(t[8], "{:.1f}")
        )
        in d
    )
    e = gs.PRED_DEFAULT_OVER_EAGER
    assert (
        "default over eager: {:.3f} to {:.3f} at concurrency 1, {:.3f} to {:.3f} at 8, "
        "{:.3f} to {:.3f} at 32".format(*e[1], *e[8], *e[32])
    ) in d
    lo, hi = gs.PRED_VLLM_VS_1214
    assert round((hi - 1) * 100) == round((1 - lo) * 100) == 4
    assert "within 4% of its mean in the 2026-12-14 session" in d
    assert gs.GATE_CELLS == 6 and "six cells" in d and "All six gate cells pass." in d
    assert f"within {gs.TARGET_TTFT:.2f} times vLLM's at concurrency 1" in d
    assert f"({gs.TARGET_C8:.2f} of vLLM's tokens/s)" in d
    assert f"concurrency 1 ({gs.TARGET_C1:.2f}) is not met" in d


def test_the_gate_and_the_parts_are_the_docs():
    from bench import gprefill_gate as g

    d = _doc()
    assert g.ENGINES == ("paged_fused_graph", "paged_fused_graph_compiled")
    assert g.BATCHES == (1, 8, 32)
    assert (
        "of {}, {}, {} and {} tokens by request index".format(*g.gate_lengths(4, 128))
        in d
    )
    assert "`python -m bench.gprefill_gate --max-tokens 128`" in d
    assert "parts `gp_gate,short_gp`" in d
    assert "Two orders: vLLM, default, eager; then eager, default, vLLM." in d


def test_the_why_quotes_the_profile_and_the_last_session():
    bd = json.loads((ROOT / "results" / "ttft_profile" / "breakdown.json").read_text())
    d = _doc()
    t = bd["ttft_c1_short"]
    legs = t["nanoserve_default"]["ttft_spans_a"]["legs_ms_p50"]
    assert (
        f"{legs['prefill']:.1f} of the {legs['total']:.1f} ms is the prefill leg" in d
    )
    rest = sum(
        legs[k]
        for k in ("request", "submit", "queue", "deliver", "handler", "response")
    )
    assert f"come to {rest:.1f} ms together" in d
    a = bd["admission_b1_23_tokens"]
    e, g = a["admitprof_b1"], a["admitprof_b1_gprefill"]
    assert (
        f"takes {e['admit_ms_median']:.1f} ms with the GPU busy for {e['gpu_busy_ms']:.1f}"
        in d
    )
    assert f"({int(e['kernels_per_admit']):,} kernels)" in d
    assert f"it takes {g['admit_ms_median']:.1f} ms" in d
    gp = t["nanoserve_default_gprefill"]
    assert (
        f"first token came at {gp['ttft_spans_a']['ttft_ms_p50']:.2f} and "
        f"{gp['ttft_spans_b']['ttft_ms_p50']:.2f} ms, "
        f"{gp['ttft_spans_a']['ratio_to_vllm_p50']:.2f} and "
        f"{gp['ttft_spans_b']['ratio_to_vllm_p50']:.2f} times vLLM's"
    ) in d
    fd = json.loads((ROOT / "results" / "fused_default" / "summary.json").read_text())
    c1 = fd["session"]["cells"]["1"]
    v, n = (c1["vllm_first"], c1["nanoserve_first"])
    assert (
        f"measured {v['default']['ttft_p50_ms']:.1f} and {n['default']['ttft_p50_ms']:.1f} ms "
        f"against vLLM's {v['vllm']['ttft_p50_ms']:.1f} and {n['vllm']['ttft_p50_ms']:.1f}"
    ) in d
    shift = (
        gp["ttft_spans_a"]["ttft_ms_p50"]
        - t["nanoserve_default"]["ttft_spans_a"]["ttft_ms_p50"]
    )
    assert f"the screen's {abs(shift):.1f} ms in each order" in d
    shift_b = (
        gp["ttft_spans_b"]["ttft_ms_p50"]
        - t["nanoserve_default"]["ttft_spans_b"]["ttft_ms_p50"]
    )
    assert round(abs(shift_b), 1) == round(abs(shift), 1)


# Files changed since the 12-14 pin for work its session does not run: each
# pinned to its exact content (git blob) with the reason. A later change to
# one of them fails the pin test until it is listed again here with its new
# blob and reason; an unlisted change fails it outright.
LATER = {
    # D-P-1's prompt lengths, counted offline (docs/rl_dp1_t4.md, 2027-01-02)
    "bench/rl_dp1_prompts.py": (
        "20123b83a5aa0c0dbc678e99cdcdac1e7150ba56",
        "counts training prompts on the CPU; not run by any pinned session",
    ),
    # README and Pages rendering, rounded against nanoserve (README
    # rounding pass, 2026-12-30): no GPU session imports either
    "bench/fill_readme.py": (
        "4b2ac231032bf6c8aebd4ab2640080b523c42a80",
        "the README benchmark block rendered from compare.json with directed"
        " rounding; not run by any pinned session",
    ),
    "bench/site.py": (
        "e30372cf0d4b14786b5559c9c452e8effe3f1d8b",
        "the Pages build: targets read by recorded date, directed rounding;"
        " not run by any pinned session",
    ),
    # the T4 skinny-GEMM table as the default (docs/gemv_default.md): with
    # NANOSERVE_GEMV_TABLE unset a Tesla T4 (sm75) now loads it, so the T4
    # sessions pinned here ran without what a T4 now runs by default;
    # NANOSERVE_GEMV_TABLE=0 restores their setting. No other GPU (the L4
    # sessions) gets a table, and an explicit path or kwarg acts as before
    "server/decode_gemm.py": (
        "76c4ed1ecf5c43fa7d9032c39994a75090499273",
        "the device default when NANOSERVE_GEMV_TABLE is unset: the T4 table"
        " on a Tesla T4 at sm75 only, not for tensor parallel, a pipeline"
        " model, LoRA or a model with none of its shapes; report() gains"
        " gemv_table_default",
    ),
    "server/engine.py": (
        "7ca820e0b4b21a7dbb3637962ba674b491422168",
        "a comment above decode_gemm.apply: the table's T4 default; no code;"
        " a cancel for a request that has finished is dropped (_live, on_finish"
        " as a property); scheduling and the decode step are unchanged",
    ),
    "server/kernels/skinny_gemm.py": (
        "a4494f54d16127a05f638f0ceb3fd406212e929f",
        "DEFAULT_TABLES, default_table and env_unset added; table_path_from_env"
        " reads 0, off, false, no and the empty string as off",
    ),
    # the multi-LoRA graph path: every change is under `self.lora is not
    # None` or in the LoRA engine list; the session served no adapters
    "server/lora.py": (
        "ac8057c48d2af7f3094f33519737617f06506591",
        "LoRA only; the kernel as the graphed default, set in make_static;"
        " async_copy (pinned staging, side-stream copy) on by default, its"
        " pinned buffers reserved when the bank is built; drain();"
        " unload() accepts a queued load; q/k/v deltas in one launch"
        " (set_qkv_fused, off by default) and the all-base skip (skip_idle,"
        " on by default); int8 banks (quant='int8', off by default) and"
        " slot_bytes; a float bank's packs, staging and deltas unchanged",
    ),
    # a hook before each bucket's capture, None by default (the merged
    # catch-up records its two-row bucket without the fused launch)
    "server/kernels/graph_step.py": (
        "11f0e3ac77fc70070c5bbdece58687c0082f2ce9",
        "GraphedDecode(before_capture=None): called before each capture when"
        " set; alt_capture=None: a second recording per bucket only when set;"
        " compiled_layers gives each attention's layer_idx as a 0-d CPU"
        " tensor while the layers are compiled (docs/compile_recompiles_t4.md):"
        " on the fused path, which the compiled sessions here ran, the same"
        " graph count and the same logits and pools (tests/"
        "test_compiled_layers.py); backend and flag constants",
    ),
    # the cache's update outside dynamo and both lookups through int(): the
    # same pool writes and handle; only a compiled unfused layer (spec_graph,
    # the draft model's compiled verify) traced it before
    "server/kernels/paged_runtime.py": (
        "83fcd97bec952fd79b0c87777812ccba50e305a8",
        "NanoPagedCache.update under torch.compiler.disable; update and"
        " fused_args read layer_idx through int()",
    ),
    # the LoRA delta kernel: a fused q/k/v launcher added beside the
    # per-projection one, which is unchanged; only LoRA forwards call either
    "server/kernels/lora_delta.py": (
        "bf02b00e685326f410b156e3917b53766039d697",
        "lora_qkv_delta_, its kernel and per_projection_cfg added; the int8"
        " bank's format (quantize_int8) and its QUANT branch in the delta"
        " kernel, off for a float bank, whose arithmetic is unchanged",
    ),
    # the LoRA delta microbench gains a --qkv-profile mode; the session ran
    # no microbench
    "bench/lora_delta_bench.py": (
        "b8872c639dec4750ecb794407854f581ee5eaca0",
        "LoRA microbench only: --qkv-profile and --int8-profile added",
    ),
    "server/spec_graph.py": (
        "44f3e339a7cd0e475a0989e4052a7dd564df20f0",
        "SpecGraphState passes graph_before_capture through, None by default",
    ),
    "server/paged_exec.py": (
        "3d0b68fb3ec4fed4fc36c7af08cd5028dbf0ea35",
        "LoRA guards, set_rows before the replay check, under self.lora; a"
        " graph_steps counter no step reads; graph_before_capture, None by"
        " default; the all-base replay choice, under self.lora; tensor"
        " parallel's init op carries the graph settings and graphs are"
        " allowed there, under self._tp; a state registers with a tensor-parallel"
        " control (tp.register) when it has one, which no single-device"
        " session has (docs/tp_graph.md); the local argmax under tensor"
        " parallel (local_argmax, ids_step_ok, step(ids=...), ids_from_lead,"
        " ids_steps; on by default at two ranks,"
        " NANOSERVE_TP_LOCAL_ARGMAX=0 turns it off), which no"
        " single-device session reaches (docs/tp_local_argmax.md); the batched"
        " admit and decode step record sampling log-probs for requests with"
        " SamplingParams.logprobs (off by default; _admit_row, _take_tokens),"
        " and can_overlap is False for a batch with such a row; CppAllocator"
        " records its num_blocks, which no engine step reads",
    ),
    # tensor parallel with CUDA graphs (docs/tp_graph.md): the all-reduce
    # moved into a helper, the same in-place call, and a graph break under
    # dynamo; the eager --tp engines run the same ops
    "server/tensor_parallel.py": (
        "b0b540cedd51b1105c531590a2797615836af00f",
        "RowParallelLinear's all-reduce through _all_reduce, the same"
        " dist.all_reduce, wrapped in torch.compiler.disable; docstring;"
        " TPControl.register/drop_graphs and close_process, the ranks'"
        " teardown (graphs dropped, then a watched destroy_process_group);"
        " the LM head split by vocabulary under tensor parallel"
        " (VocabParallelHead, NANOSERVE_TP_VOCAB_HEAD=0 keeps it replicated),"
        " which only --tp sessions load (docs/tp7b_gap.md); each rank prints"
        " its head (HEAD_LOG) once sharded, and NANOSERVE_TP_VOCAB_HEAD is"
        " parsed explicitly; the worker sets rank 0's local-argmax choice on"
        " the state before each step (docs/tp_local_argmax.md)",
    ),
    # the local argmax on the split head (docs/tp_local_argmax.md): only a
    # long tensor (token ids) takes the new branch, which only --tp states
    # with NANOSERVE_TP_LOCAL_ARGMAX=1 produce
    "server/batched.py": (
        "9ae8c59945a491221a5dc476c134ddf7a2e28cc5",
        "_sample_batch takes token ids (a long tensor) from the local argmax"
        " as the step's tokens; greedy rows are the argmax as before, and"
        " sampling rows draw in one vectorized call (_sample_rows) instead of"
        " a per-row loop through model.sample; the temperature divide and"
        " softmax now run in fp32 (the loop ran them in the logits' dtype,"
        " fp16 on CUDA), so the distribution matches up to that rounding, and"
        " a seeded run's tokens can differ from the loop's; with lp_out,"
        " the chosen tokens' log-probs from the same probabilities after the"
        " draw (SamplingParams.logprobs, off by default), and a request for"
        " them on a path without lp_out is refused",
    ),
    "server/request.py": (
        "bf0171c71c0eec40c12c5734b87e132a7aaa7dc0",
        "SamplingParams.logprobs (off by default) and Request.output_logprobs"
        " (empty unless asked): sampling log-probs for the RL rollouts, which"
        " no greedy session asks for",
    ),
    "bench/gprefill_diag.py": (
        "9332f307c8b981f173dd1e51304fd38c9cfb93b5",
        "its _sample_batch wrapper passes on extra arguments (the log-probs"
        " box); what it records is unchanged",
    ),
    "server/tp_argmax.py": (
        "15321b442106a05486c850192d9a010296b4138d",
        "new: the local argmax for tensor parallel, on by default at two"
        " ranks only (0 turns it off); no single-device path imports it",
    ),
    "serve.py": (
        "8eeabd294f2190e6124abfbee26f32ea51d20558",
        "TP_ENGINES: --tp also accepts paged_fused_graph and"
        " paged_fused_graph_compiled; paged and paged_fused unchanged; a TP"
        " rank ends through close_process, not destroy_process_group;"
        " --lora-quant (LoRA only, default fp16)",
    ),
    # the local argmax with both arms in one process (docs/tp_argmax_alt_t4.md),
    # added for that session; no served path imports it
    "bench/tp_argmax_alt.py": (
        "12334983e68fec06f4c97c9bfd1ee70b6afe931a",
        "added for a later session: both arms of the local argmax in one"
        " two-rank process, picked per pass with state.step(ids=...)",
    ),
    # the two-GPU step profiler and the all-reduce bench (docs/tp7b_gap.md),
    # added for the profiling session; no served path imports them
    "bench/tp_stepprof.py": (
        "5318d1fd8978002379b8b5cf5e5ecfdf8a34c62f",
        "added for a later session; the step mark left out of the"
        " kernels (split_events), the all-gather kind and the head's form"
        " in the result",
    ),
    "bench/nccl_ar.py": (
        "60869f5745fa5fcb826933061232ca18a224b878",
        "added for a later session",
    ),
    "bench/tp_check.py": (
        "555d7f1a85a7f835e3e09b8fcac6024b03cfa149",
        "--graphs and --compile added, off by default; without them each run"
        " builds a fresh eager state as before; graph_steps in the result;"
        " ranks end through close_process and a rank alive after the join"
        " is killed (_reap)",
    ),
    # bench.lora_study --graphs, its replay counts, and the refusal of a
    # captured run that did not replay; the session ran no LoRA study
    "bench/lora_study.py": (
        "a33c1f90fa2d066cfe68480d281e09d931bbfb9d",
        "LoRA study only (idle_k added; --swap-ab arms and host time added;"
        " --fixed-ab arms, --only and the timed-part clock added; --int8-ab"
        " arms, tokens and their agreement added; --quality, int8 vs fp16"
        " adapters' logits)",
    ),
    # foreign_processes takes an optional ps table (tests); with none it reads
    # the live one exactly as the pinned sessions did
    "bench/compare.py": (
        "4ab78698051221e53d18755d31357dd8ef0f08e8",
        "foreign_processes(ps_output=None) unchanged for its callers; GpuWatch"
        " samples stamped with their read time, summary() of them unchanged;"
        " the nanoserve_default_gemv server added, NANOSERVE_GEMV_TABLE in"
        " its environment alone (docs/gemv_c1.md); the nanoserve_default_tp"
        " server added (docs/tp_graph.md); the vllm_tp_nopc server added,"
        " vllm_spec's tp and kv_blocks off by default, --save-texts off by"
        " default, each cell's ready_s recorded, --warmup-at-concurrency off"
        " by default (docs/tp7b_vllm.md); the nanoserve_default_tp_la and"
        " nanoserve_default_tp_fg servers added, the local argmax set on or"
        " off in their environment alone (docs/tp_argmax_alt_t4.md); the"
        " nanoserve_default_tp_rep server added, the LM head kept replicated"
        ' in its environment alone (docs/tp_graph.md, "Since"); the'
        " shared-prefix-800 and -1500 workloads and the vllm_tuned server added,"
        " vllm_spec's tuned off by default (docs/long_prefix_t4.md)",
    ),
    # DraftSpecEngine's profile and adapt flags, both off by default; the
    # session served no draft model
    "server/spec_draft.py": (
        "5608128e9e8df010504bd86fe7935b49fa2193ca",
        "spec_draft only: per-round profile, fixed-length drafts, the graphed"
        " drafter, the graphed verify, the merged catch-up and the engine's"
        " compiled-layers flag, all off by default",
    ),
    # two parts added (gemv_gate, short_gemv) and their constant; no part the
    # pinned sessions ran changed (docs/gemv_c1.md)
    "scripts/repro_t4.py": (
        "b25ed6eb21809dfe05b643d8185df69456899f30",
        "the gemv_gate and short_gemv parts and SHORT_1_8 added; the"
        " tp_graph_l4 part added (docs/tp_graph.md); the tensor-parallel"
        " parts set NANOSERVE_TP_VOCAB_HEAD=0, the replicated LM head every"
        " result they back was measured with (before 8658d313); the"
        " attn_served part added, attn_sweep's command without the sweep"
        " variants (docs/prefix_ceiling_t4.md, addendum 2); the"
        " cascade_sweep and cascade_confirm parts and CASCADE_SWEEP,"
        " CASCADE_CELLS added (docs/cascade_kernel_t4.md); the long_prefix"
        " part added (docs/long_prefix_t4.md); every other part unchanged",
    ),
    "server/service.py": (
        "ea987b7a0323e8739f8cbe44e676d516157595e5",
        "the engines that accept LoRA adapters; decode_gemm in the server's"
        " info (what the merge and the skinny-GEMM table applied); lora_quant"
        " (LoRA only, None by default); a request the engine can never run gets"
        " a 400 before any header, a length check that tokenizes only prompts"
        " near the pool's size, and temperatures below 0.01 decode greedily;"
        " gauges in /metrics: cancels not acted on, entries kept per request and"
        " CUDA bytes allocated",
    ),
    "bench/constrained_suite.py": (
        "b9aa48a1a3a344c7bf243b971eaf42cfe8aee525",
        "--concurrency, constrained-vs-plain rounds and --host-cost for the T4"
        " constrained-decoding session (docs/constrained_t4.md)",
    ),
    "bench/weight_quant_served.py": (
        "749a65ab0e46a691adb06cc1d7a42fe292d8915d",
        "added: weight-only int8 against fp16 on the served engine, paired"
        " tok/s per round, for the T4 sessions (docs/weight_quant_t4.md);"
        " rewrites its file after every round since session 2; records the"
        " int8 GEMV's launches and table size (docs/int8_gemv_t4.md)",
    ),
    "server/weight_quant.py": (
        "ad840704c6f72f73e5d7f9000e275e39c451eed4",
        "Int8Linear runs server/kernels/int8_gemv.linear (kernel 'gemv');"
        " quant mode int8_aten keeps torch's int8pack_mm, the path the pinned"
        " sessions and PR 105 ran; int4 unchanged (docs/int8_gemv_t4.md)",
    ),
    "server/kernels/int8_gemv.py": (
        "74846ce12ea3c5563edc182a5faf72339b5af624",
        "added: the Triton weight-only int8 decode GEMV; only Int8Linear calls"
        " it, and only quantized runs build Int8Linear (docs/int8_gemv_t4.md)",
    ),
    "bench/int8_gemv_bench.py": (
        "9cbfc71ac3472a9e339e6244467c5ae4b65f0378",
        "added: the int8 GEMV microbench for the T4 profile session"
        " (docs/int8_gemv_t4.md); imports gemv_bench's timing, changes nothing",
    ),
    "bench/long_prefix.py": (
        "c7fbb78ec393ae442dc47ce242640c275252cc23",
        "added: the rules that lengthen the shared prefix for the 800 and 1,500"
        " token workloads; shared-prefix itself unchanged"
        " (docs/long_prefix_t4.md)",
    ),
    # the cancellation soak (docs/cancel_soak_t4.md): an HTTP client and the
    # near-tie check of what it finds; no engine or server path imports them
    "bench/cancel_soak.py": (
        "e09803b83718ac4d3012736c1e559d28da8c4408",
        "added: the soak's client and its leak checks (docs/cancel_soak_t4.md)",
    ),
    "bench/cancel_soak_explain.py": (
        "034c2d4cf9be9626abb6f0a58c6b17c9cea4f8ed",
        "added: is a mismatched text a near tie (docs/cancel_soak_t4.md)",
    ),
    # the cascade kernel session (docs/cascade_kernel_t4.md): candidates
    # timed alone in the micro bench; no engine or server path imports them
    "server/kernels/cascade_attention.py": (
        "0ab0dcad8bcf0124ad96f2055b1b28b394e145cd",
        "added: the cascade attention pair (prefix pass and row pass) and its"
        " torch mirror; only bench/fused_attn_bench.py and its compile check"
        " import it",
    ),
    "server/kernels/fused_rope_attention.py": (
        "0362858b086a45f1db0326aaa00dcbc801c242d1",
        "the grouped kernel gains a broadcast form (bcast, off by default);"
        " the per-head kernel and every path the pinned sessions ran"
        " unchanged",
    ),
    "bench/fused_attn_bench.py": (
        "2d7de664ffce597ebf11e98f5aecc0bd51df5730",
        "the cs_/cl_/cb_ cascade and gb_ grouped-broadcast variants, their"
        " checks against the per-head kernel and the torch reference, and the"
        " sm_75 compile helper added; micro writes its file after each cell"
        " and the record's GPU fields are read at the first write; every"
        " variant the pinned sessions timed unchanged",
    ),
    "bench/cascade_kernel_compile.py": (
        "af54b2735f558ef9c83bfc18dc3e631e8ec6b385",
        "added for the cascade session: compiles its candidates for sm_75"
        " without a card and records their shared memory",
    ),
    "server/spec_eagle.py": (
        "4363695532168dd6a63ee7eb6ebee6c9ce47c4b6",
        "added: the EAGLE-style draft head, its loss and the offline replay"
        " for the go/no-go check (docs/spec_eagle_check_t4.md); only"
        " scripts/spec_eagle_check.py imports it, no engine or server path",
    ),
    "bench/kernel_fair.py": (
        "ac8895b1b066b0a30fdc4d74c52408b29418abdd",
        "added: the contiguous kernel against SDPA with and without the key and"
        " value copies (docs/kernel_fair_t4.md); only its scorer and"
        " scripts/kaggle_kernel_fair.py use it",
    ),
}
SCORER = re.compile(r"bench/[A-Za-z0-9_]+_summary\.py")


def pin_violations(changed, added, blob, later=LATER) -> list[str]:
    """What breaks the pin: a file the pinned session runs changed since and
    not listed in `later`, or listed with other content than its blob there;
    an added file that is neither a scorer one level under bench/ nor listed
    in `later` with the blob it has now (a module the pinned session never
    imports, added for a later session). Parts added to scripts/repro_t4.py
    are checked by line counts in the test."""
    rest = [f for f in changed if f != "scripts/repro_t4.py"]
    bad = listed_violations(rest, blob, later)
    extra = [f for f in added if not SCORER.fullmatch(f)]
    bad += [f"{f}: added, not a scorer" for f in extra if f not in later]
    bad += listed_violations([f for f in extra if f in later], blob, later)
    return bad


def listed_violations(changed, blob, later=LATER) -> list[str]:
    """Every changed file must be listed in `later` with the blob it has now.
    No exceptions here: the TP pin (tests/test_tp_l4.py) calls this as is,
    scripts/repro_t4.py included."""
    bad = []
    for f in changed:
        if f not in later:
            bad.append(f"{f}: changed since the pin and not listed")
        elif blob(f) != later[f][0]:
            bad.append(f"{f}: changed since it was listed")
    return bad


def test_listed_violations_has_no_exceptions():
    later = {"server/a.py": ("b1", "why")}
    assert listed_violations(["server/a.py"], lambda f: "b1", later) == []
    assert listed_violations(["scripts/repro_t4.py"], lambda f: "b1", later) == [
        "scripts/repro_t4.py: changed since the pin and not listed"
    ]
    assert listed_violations(["server/c.py", "server/a.py"], lambda f: "b9", later) == [
        "server/c.py: changed since the pin and not listed",
        "server/a.py: changed since it was listed",
    ]


def test_pin_violations_catches_each_unlisted_change():
    later = {"server/a.py": ("b1", "why")}

    def blob(f):
        return {"server/a.py": "b1", "server/c.py": "b3"}.get(f, "b2")

    ok = pin_violations(["server/a.py", "scripts/repro_t4.py"], [], blob, later)
    assert ok == []
    assert pin_violations(["server/c.py"], [], blob, later)  # unlisted
    assert pin_violations(["server/a.py"], [], lambda f: "b9", later)  # new content
    assert pin_violations(["server/a.py.bak"], [], blob, later)  # not a prefix match
    assert pin_violations(["bench/x.py"], [], blob, later)  # bench is run too
    assert pin_violations([], ["bench/x_summary.py"], blob, later) == []
    for f in (
        "bench/sub/x_summary.py",
        "bench/x.py",
        "server/x_summary.py",
        "bench/x_summary.py.orig",
    ):
        assert pin_violations([], [f], blob, later) == [f"{f}: added, not a scorer"]
    # an added module passes only when listed with the blob it has now
    listed = {**later, "bench/x.py": ("b1", "added for a later session")}
    assert pin_violations([], ["bench/x.py"], lambda f: "b1", listed) == []
    assert pin_violations([], ["bench/x.py"], lambda f: "b2", listed) == [
        "bench/x.py: changed since it was listed"
    ]


def test_the_pin_is_an_ancestor_and_the_session_runs_its_code():
    w = _wrapper()

    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)

    assert len(w.REF) == 12
    assert git("merge-base", "--is-ancestor", w.REF, "HEAD").returncode == 0
    ran = ("bench/", "server/", "scripts/repro_t4.py")
    # no file the pinned session ran has changed since, beyond what later
    # sessions added and this one does not run: new scorers
    # (bench/<name>_summary.py) and parts added to scripts/repro_t4.py
    # (lines inserted anywhere, none removed or changed)
    changed = git(
        "diff", "--name-only", "--diff-filter=a", w.REF, "HEAD", "--", *ran
    ).stdout.split()
    num = git("diff", "--numstat", w.REF, "HEAD", "--", "scripts/repro_t4.py")
    assert all(line.split()[1] == "0" for line in num.stdout.splitlines()), num.stdout
    added = git(
        "diff", "--name-only", "--diff-filter=A", w.REF, "HEAD", "--", *ran
    ).stdout.split()

    def blob(f):
        return git("rev-parse", f"HEAD:{f}").stdout.strip()

    assert pin_violations(changed, added, blob) == []
    pinned_parts = w.PARTS.split(",")
    assert "tp_l4" not in pinned_parts
    # the pin has the gate, the parts and the default
    assert (
        'if "short_gp" in PARTS:' in git("show", f"{w.REF}:scripts/repro_t4.py").stdout
    )
    assert (
        "graph_prefill_default=True" in git("show", f"{w.REF}:server/engine.py").stdout
    )


# --- 2026-12-14: the pre-merge gate --------------------------------------------

PREDICTION_BYTES = 10084
PREDICTION_SHA256 = "a3b42368c5e4200b743bd8b4fa7fd5dbffefcf1d98e794b580e2b261477b7e4e"
PREMERGE = ROOT / "results" / "gprefill_default" / "premerge_gate"


def test_the_prediction_as_pushed_is_a_byte_prefix():
    import hashlib

    raw = (ROOT / "docs" / "gprefill_default.md").read_bytes()
    assert hashlib.sha256(raw[:PREDICTION_BYTES]).hexdigest() == PREDICTION_SHA256
    assert raw[PREDICTION_BYTES:].startswith(
        b"\n## 2026-12-14: the pre-merge gate failed\n"
    )


def test_the_gate_addendum_is_the_gate_files():
    g = json.loads((PREMERGE / "gp_gate.json").read_text())
    setup = json.loads((PREMERGE / "setup.result.json").read_text())
    rc = json.loads((PREMERGE / "gp_gate.result.json").read_text())
    assert setup["sha"].startswith("e6fc6e6") and not setup["dirty"] and rc["rc"] == 1
    assert g["variable_unset"] is True and g["all_pass"] is False
    d = (ROOT / "docs" / "gprefill_default.md").read_bytes()[PREDICTION_BYTES:].decode()
    flat = " ".join(d.split())
    assert f"{setup['minutes']} minutes of setup and {rc['minutes']} of gate" in flat
    assert len(g["cells"]) == 6
    assert (
        f"{['One', 'Two'][sum(c['pass'] for c in g['cells']) - 1]} cell of six passed"
        in d
    )
    for c in g["cells"]:
        fd = c["first_divergence"]
        where = "none" if fd is None else f"row {fd['row']}, token {fd['at']}"
        row = f"| {c['engine']} | {c['max_batch']} | {c['rows_token_exact']} of {c['requests']} | {where} |"
        assert row in d
        assert c["rows_full_length"] == c["requests"]
        assert c["graph_prefill_off"] is False and c["graph_prefill_default"] is True
    reps = [c["replays_default"] for c in g["cells"]]
    assert f"replayed it ({min(reps)} to {max(reps)} admissions)" in flat
