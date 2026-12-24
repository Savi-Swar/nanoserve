"""The T4 tensor-core attention session (docs/tc_t4.md): its scorer on
synthetic outputs, the server arm, the repro part, the Kaggle wrapper, and
the doc's bands against the scorer's."""

from __future__ import annotations

import copy
import json
import pathlib
import subprocess
import sys

import pytest

from bench import compare
from bench import tc_t4_summary as s

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/tc_t4.md"
SHA = "d" * 40
# the prediction as first pushed (122a9101): later text only appends
PUSHED_BYTES = 6713
PUSHED_SHA256 = "54660b8f485b5b7cba893d9c3a8caa1509c419c2aebc06520a16a3de633f5665"


def _runs(tps, n=3, text="a", tokens=4096):
    return [
        {
            "tokens_per_s": tps + 0.5 * k,
            "completion_tokens": tokens,
            "errors": 0,
            "samples": [{"prompt_id": i, "text_sha": text} for i in range(32)],
        }
        for k in range(n)
    ]


def _compare(order, vllm=1100.0, ph=1220.0, tc=1300.0, c8=(450.0, 452.0, 470.0)):
    tps = {s.VLLM: (c8[0], vllm), s.PH: (c8[1], ph), s.TC: (c8[2], tc)}
    cells = [
        {"server": srv, "concurrency": c, "runs": _runs(tps[srv][i])}
        for i, c in enumerate(s.CONCURRENCY)
        for srv in s.SERVERS[order]
    ]
    return {"complete": True, "cells": cells}


def _sweep(tc=2.0, ph=5.0, spread=0.05):
    def m(x):
        return {"mean": x, "min": x - spread, "max": x + spread}

    return {
        "rows": [
            {
                "ctx": 396,
                "B": 32,
                "shared": sh,
                "ms_per_step": {s.SERVED_TC: m(tc), s.SERVED_PH: m(ph)},
            }
            for sh in (0, 320)
        ]
    }


def _prof(step, spread=0.2):
    return {
        "results": [
            {
                "B": 32,
                "ctx_tokens": 396,
                "step_ms_mean": step,
                "step_ms_min": step - spread,
                "step_ms_max": step + spread,
            }
        ]
    }


def _session(**kw):
    d = {
        "setup.result": {
            "sha": SHA,
            "dirty": "",
            "rc_checkout": 0,
            "rc_sync": 0,
            "rc_vllm": 0,
        },
        "cuda.result": {"rc": 0},
        "attn_correct": {"all_pass": True},
        "attn_sweep": _sweep(),
        "stepprof_f1": _prof(24.0),
        "stepprof_f3": _prof(21.5),
    }
    for o in s.ORDERS:
        d[f"headline_tcab_{o}"] = _compare(o, **kw)
    return d


def test_a_clean_met_session_holds_every_item():
    out = s.score(_session(), SHA)
    assert out["items"] == {str(i): True for i in range(1, 11)}
    assert out["verdict"] == "met"
    o = out["orders"]["vllm_first"]
    assert o["tc_vs_vllm_32"]["ratio"] == pytest.approx(1300.5 / 1100.5)
    assert o["agree_tc_ph_32"] == 32


@pytest.mark.parametrize(
    ("tc", "held"),
    [(1265.1, True), (1265.0, False)],  # 1265.5 / 1100.5 = 1.1499..
)
def test_item_6_target_edge(tc, held):
    out = s.score(_session(tc=tc), SHA)
    r = out["orders"]["nanoserve_first"]["tc_vs_vllm_32"]["ratio"]
    assert (r >= s.TARGET) is held
    assert out["items"]["6"] is held
    assert out["verdict"] == ("met" if held else "missed")


def test_item_6_needs_ranges_apart():
    d = _session(tc=1300.0)
    run = d["headline_tcab_vllm_first"]["cells"]
    vllm32 = next(c for c in run if c["server"] == s.VLLM and c["concurrency"] == 32)
    vllm32["runs"][2]["tokens_per_s"] = 1300.2  # one vLLM run inside tc's range
    for r in vllm32["runs"][:2]:
        r["tokens_per_s"] = 1000.0  # mean still low: ratio above 1.15
    out = s.score(d, SHA)
    rr = out["orders"]["vllm_first"]["tc_vs_vllm_32"]
    assert rr["ratio"] >= s.TARGET and not rr["apart_above"]
    assert not out["items"]["6"] and out["verdict"] == "missed"


def test_item_6_needs_each_order():
    d = _session()
    d["headline_tcab_nanoserve_first"] = _compare("nanoserve_first", tc=1200.0)
    out = s.score(d, SHA)
    assert not out["items"]["6"] and out["verdict"] == "missed"


@pytest.mark.parametrize(
    ("tc", "held"),
    [(1243.1, True), (1243.0, False), (1430.0, True), (1430.2, False)],
)
def test_item_5_band_edges(tc, held):
    # (tc + 0.5) / 1100.5 against [1.13, 1.30]
    assert s.score(_session(tc=tc), SHA)["items"]["5"] is held


@pytest.mark.parametrize(
    ("tc", "held"), [(1244.5, True), (1244.4, False), (1403.0, True), (1403.1, False)]
)
def test_item_4_band_edges(tc, held):
    # (tc + 0.5) / 1220.5 against [1.02, 1.15]
    assert s.score(_session(tc=tc), SHA)["items"]["4"] is held


def test_item_4_needs_ranges_apart_above_the_per_head_arm():
    d = _session(tc=1260.0, ph=1220.0)
    cell = next(
        c
        for c in d["headline_tcab_vllm_first"]["cells"]
        if c["server"] == s.PH and c["concurrency"] == 32
    )
    cell["runs"][0]["tokens_per_s"] = 1261.0
    cell["runs"][1]["tokens_per_s"] = 1180.0
    assert not s.score(d, SHA)["items"]["4"]


@pytest.mark.parametrize(
    ("ph", "held"), [(1155.1, True), (1155.0, False), (1287.0, True), (1287.1, False)]
)
def test_item_7_band_edges(ph, held):
    # (ph + 0.5) / 1100.5 against [1.05, 1.17]
    assert s.score(_session(ph=ph), SHA)["items"]["7"] is held


@pytest.mark.parametrize(
    ("c8tc", "held"), [(436.5, True), (436.4, False), (486.0, True), (486.1, False)]
)
def test_item_8_band_edges(c8tc, held):
    # (c8tc + 0.5) / 450.5 against [0.97, 1.08]
    assert s.score(_session(c8=(450.0, 452.0, c8tc)), SHA)["items"]["8"] is held


@pytest.mark.parametrize(
    ("tc", "held"),
    [(1.25, True), (1.24, False), (3.5, True), (3.51, False)],
)
def test_item_2_kernel_band_edges(tc, held):
    d = _session()
    d["attn_sweep"] = _sweep(tc=tc, ph=5.0, spread=0.0001)
    assert s.score(d, SHA)["items"]["2"] is held


def test_item_2_reads_the_shared_cell_and_needs_ranges_apart():
    d = _session()
    d["attn_sweep"] = _sweep(tc=2.0, ph=5.0)
    d["attn_sweep"]["rows"][0]["ms_per_step"][s.SERVED_TC]["mean"] = 4.9  # unshared
    out = s.score(d, SHA)
    assert out["items"]["2"] and out["kernel_396_b32_shared"]["ratio"] == 0.4
    assert out["kernel_396_b32_unshared"]["ratio"] == pytest.approx(0.98)
    d["attn_sweep"] = _sweep(tc=3.0, ph=5.0, spread=1.1)
    assert not s.score(d, SHA)["items"]["2"]


@pytest.mark.parametrize(
    ("f3", "held"), [(23.2, True), (23.21, False), (19.0, True), (18.99, False)]
)
def test_item_3_step_band_edges(f3, held):
    d = _session()
    d["stepprof_f1"], d["stepprof_f3"] = _prof(24.0, 0.01), _prof(f3, 0.01)
    assert s.score(d, SHA)["items"]["3"] is held


def test_item_3_needs_ranges_apart():
    d = _session()
    d["stepprof_f1"], d["stepprof_f3"] = _prof(24.0, 1.0), _prof(22.5, 1.0)
    assert not s.score(d, SHA)["items"]["3"]


def test_item_9_counts_prompts_with_one_text_across_both_arms():
    d = _session()
    for o in s.ORDERS:
        for c in d[f"headline_tcab_{o}"]["cells"]:
            if c["server"] == s.TC and c["concurrency"] == 32:
                for r in c["runs"]:
                    for smp in r["samples"][:25]:
                        smp["text_sha"] = "b"  # 25 prompts differ from per-head
    out = s.score(d, SHA)
    assert out["orders"]["vllm_first"]["agree_tc_ph_32"] == 7
    assert not out["items"]["9"]
    for o in s.ORDERS:
        for c in d[f"headline_tcab_{o}"]["cells"]:
            if c["server"] == s.TC and c["concurrency"] == 32:
                for r in c["runs"]:
                    r["samples"][24]["text_sha"] = "a"
    assert s.score(d, SHA)["orders"]["vllm_first"]["agree_tc_ph_32"] == 8
    assert s.score(d, SHA)["items"]["9"]


def test_a_text_that_changes_between_runs_does_not_agree():
    d = _session()
    c = next(
        x
        for x in d["headline_tcab_vllm_first"]["cells"]
        if x["server"] == s.PH and x["concurrency"] == 32
    )
    c["runs"][1]["samples"][0]["text_sha"] = "z"
    assert s.agreement(d["headline_tcab_vllm_first"], s.TC, s.PH, 32) == 31


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["cuda.result"].update(rc=1),
        lambda d: d.update({"cuda.result": None}),
        lambda d: d["attn_correct"].update(all_pass=False),
        lambda d: d.update({"attn_correct": None}),
    ],
)
def test_item_1_fails_and_the_verdict_is_void(change):
    d = _session()
    change(d)
    out = s.score(d, SHA)
    assert not out["items"]["1"] and out["verdict"] == "void"


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["setup.result"].update(sha="e" * 40),
        lambda d: d["setup.result"].update(sha="d" * 7),
        lambda d: d["setup.result"].update(dirty=" M x"),
        lambda d: d["setup.result"].update(rc_checkout=1),
        lambda d: d["setup.result"].update(rc_sync=1),
        lambda d: d["setup.result"].update(rc_vllm=1),
        lambda d: d["headline_tcab_vllm_first"].update(complete=False),
        lambda d: d["headline_tcab_nanoserve_first"]["cells"].pop(),
        lambda d: d["headline_tcab_vllm_first"]["cells"][0]["runs"].pop(),
        lambda d: d["headline_tcab_vllm_first"]["cells"][1]["runs"][0].update(
            completion_tokens=4095
        ),
        lambda d: d["headline_tcab_vllm_first"]["cells"][2]["runs"][0].update(errors=1),
        lambda d: d.update({"headline_tcab_vllm_first": None}),
    ],
)
def test_item_10_fails_and_the_verdict_is_void(change):
    d = _session()
    change(d)
    out = s.score(d, SHA)
    assert not out["items"]["10"] and out["verdict"] == "void"


def test_item_10_needs_the_servers_in_the_planned_order():
    d = _session()
    doc = d["headline_tcab_vllm_first"]
    doc["cells"] = _compare("nanoserve_first")["cells"]  # reversed in the first order
    assert not s.score(d, SHA)["items"]["10"]


def test_without_the_pinned_commit_nothing_is_complete():
    assert s.score(_session(), None)["verdict"] == "void"


def test_load_dir_reads_the_part_files(tmp_path):
    d = _session()
    for k, v in d.items():
        name = k if k.endswith(".result") else k
        (tmp_path / f"{name}.json").write_text(json.dumps(v))
        if not k.endswith(".result") and k.startswith("headline"):
            (tmp_path / f"{k}.result.json").write_text(json.dumps({"rc": 0}))
    got = s.load_dir(str(tmp_path))
    for k in ("attn_sweep", "stepprof_f1", "headline_tcab_vllm_first"):
        assert got[k] == d[k]
    assert got["setup.result"] == d["setup.result"]
    assert s.score(got, SHA)["verdict"] == "met"
    assert s.load_dir(str(tmp_path / "none"))["setup.result"] is None


def test_the_tc_server_is_the_prefix_server_with_flag_3():
    args = compare.parse_args(
        ["--servers", "vllm", "--engine", "paged_fused_graph_compiled"]
    )
    ph = compare.server_spec("nanoserve_prefix", args, 32)
    tc = compare.server_spec("nanoserve_prefix_tc", args, 32)
    assert tc.cmd == ph.cmd
    assert ph.name == s.PH and tc.name == s.TC
    assert tc.env.get("NANOSERVE_FUSED_ATTN") == "3"
    assert "NANOSERVE_FUSED_ATTN" not in (ph.env or {})


def test_repro_runs_the_three_server_part_in_two_orders(tmp_path):
    code = f"""
import importlib.util, json
s = importlib.util.spec_from_file_location('r', {str(ROOT / "scripts" / "repro_t4.py")!r})
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
compares = []
m.shutil.which = lambda name: "/usr/bin/" + name
m.sh = lambda cmd, *a, **k: 0
m.compare = lambda *a: compares.append(list(a)) or 0
m.cleanup = lambda: None
assert m.main() == 0
print(json.dumps(compares))
"""
    env = {
        "NANOSERVE_PARTS": "headline_tcab",
        "NANOSERVE_OUT": str(tmp_path / "out"),
        "PATH": "/usr/bin:/bin",
    }
    got = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert got.returncode == 0, got.stderr
    res = json.loads(got.stdout.strip().splitlines()[-1])
    shared = "--workload shared-prefix --concurrency 8 32 --runs 3"
    g = {"NANOSERVE_GRAPH_PREFILL": "1"}
    assert res == [
        [
            "headline_tcab_vllm_first",
            "vllm nanoserve_prefix nanoserve_prefix_tc",
            "paged_fused_graph_compiled",
            shared,
            g,
        ],
        [
            "headline_tcab_nanoserve_first",
            "nanoserve_prefix_tc nanoserve_prefix vllm",
            "paged_fused_graph_compiled",
            shared,
            g,
        ],
    ]
    # the scorer's server order matches the part's
    names = {"vllm": s.VLLM, "nanoserve_prefix": s.PH, "nanoserve_prefix_tc": s.TC}
    for (name, servers, *_), o in zip(res, s.ORDERS, strict=True):
        assert name == f"headline_tcab_{o}"
        assert tuple(names[x] for x in servers.split()) == s.SERVERS[o]


def test_the_wrapper_runs_the_predicted_parts(monkeypatch):
    from scripts import kaggle_tc_t4 as k

    assert k.PARTS.split(",") == [
        "setup",
        "cuda",
        "attn_correct",
        "attn_sweep",
        "stepprof",
        "headline_tcab",
    ]
    assert k.ENV["NANOSERVE_STEPPROF_FLAGS"] == "1 3"
    assert k.ENV["NANOSERVE_CUDA_TESTS"] == "tests/test_fused_rope_attention.py"
    assert k.ENV["NANOSERVE_COMPARE_CAP_S"] == "2400" and k.SESSION_S == 9000
    monkeypatch.setenv("NANOSERVE_MODEL", "x")
    monkeypatch.setenv("UV_FOO", "y")
    env = k.run_env("f" * 40)
    assert "NANOSERVE_MODEL" not in env and "UV_FOO" not in env
    assert env["NANOSERVE_SHA"] == "f" * 40 and env["NANOSERVE_PARTS"] == k.PARTS
    monkeypatch.setattr(k, "SHA", "__SHA__")
    with pytest.raises(SystemExit, match="40-hex"):
        k.main()


def test_the_doc_states_the_scorers_bands():
    doc = " ".join(DOC.read_text().split())
    assert "takes 0.25 to 0.70 of the per-head kernel's time" in doc
    assert s.KERNEL_BAND == (0.25, 0.70)
    assert "falls by 0.8 to 5.0 ms" in doc and s.STEP_SAVES_BAND == (0.8, 5.0)
    assert "1.02 to 1.15 times the per-head server's" in doc
    assert s.TC_VS_PH_BAND == (1.02, 1.15)
    assert "1.13 to 1.30 times vLLM's" in doc and s.TC_VS_VLLM_BAND == (1.13, 1.30)
    assert "at least 1.15 times vLLM's" in doc and s.TARGET == 1.15
    assert "1.05 to 1.17 times vLLM's" in doc and s.PH_VS_VLLM_BAND == (1.05, 1.17)
    assert "0.97 to 1.08 times vLLM's" in doc and s.C8_BAND == (0.97, 1.08)
    assert "at least 8 of the 32 prompts" in doc and s.AGREE_MIN == 8
    assert "the kernel stops itself at 2.5 h" in doc


def test_the_1_11x_figures_the_doc_quotes():
    r = ROOT / "results/repro_t4_fused"
    docs = {
        o: json.loads((r / f"headline_fused_{o}.json").read_text()) for o in s.ORDERS
    }
    got = {}
    for o, d in docs.items():
        for c in d["cells"]:
            if c["concurrency"] == 32:
                tps = [x["tokens_per_s"] for x in c["runs"]]
                got[(o, c["server"])] = round(sum(tps) / len(tps), 1)
    assert got[("nanoserve_first", s.PH)] == 1217.9
    assert got[("vllm_first", s.PH)] == 1221.4
    assert got[("nanoserve_first", s.VLLM)] == 1098.4
    assert got[("vllm_first", s.VLLM)] == 1100.7
    doc = " ".join(DOC.read_text().split())
    assert "1217.9 and 1221.4 tok/s against vLLM's 1098.4 and 1100.7" in doc
    assert copy.deepcopy(s.SERVERS)["vllm_first"][0] == s.VLLM


def test_a_sweep_without_the_tc_variant_scores_item_2_false():
    d = _session()
    for row in d["attn_sweep"]["rows"]:
        del row["ms_per_step"][s.SERVED_TC]
    out = s.score(d, SHA)
    assert out["kernel_396_b32_shared"] is None and not out["items"]["2"]


def test_item_6_holds_at_exactly_1_15():
    d = _session()
    for o in s.ORDERS:
        for c in d[f"headline_tcab_{o}"]["cells"]:
            if c["concurrency"] == 32 and c["server"] in (s.VLLM, s.TC):
                for r in c["runs"]:
                    r["tokens_per_s"] = 1000.0 if c["server"] == s.VLLM else 1150.0
    out = s.score(d, SHA)
    assert out["orders"]["vllm_first"]["tc_vs_vllm_32"]["ratio"] == s.TARGET
    assert out["items"]["6"] and out["verdict"] == "met"


def test_the_vllm_arm_caches_prefixes_and_the_pushed_doc_is_a_prefix():
    import hashlib

    args = compare.parse_args(
        ["--servers", "vllm", "--engine", "paged_fused_graph_compiled"]
    )
    v = compare.server_spec("vllm", args, 32)
    assert v.name == s.VLLM and "--no-enable-prefix-caching" not in v.cmd
    head = DOC.read_bytes()[:PUSHED_BYTES]
    assert hashlib.sha256(head).hexdigest() == PUSHED_SHA256
    doc = " ".join(DOC.read_text().split())
    assert "## Addendum (2026-12-25, before the pin): vLLM at its best" in doc
    assert "cascade attention has been removed" in doc
