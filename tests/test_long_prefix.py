"""The long shared-prefix session (docs/long_prefix_t4.md): its prompts, the
vLLM launches, the kernel wrapper, the scorer on synthetic sessions, the doc
against the scorer, and exact output behind a 1,500-token prefix."""

from __future__ import annotations

import copy
import importlib.util
import json
import pathlib
import re
import threading

import pytest

from bench import compare, long_prefix
from bench import long_prefix_summary as s

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/long_prefix_t4.md"
SHA = "d" * 40


# --- the prompts --------------------------------------------------------------


@pytest.mark.parametrize("name, extra", [("800", 26), ("1500", 65)])
def test_a_longer_prefix_is_the_same_prefix_with_more_rules(name, extra):
    prompts = compare.WORKLOADS[f"shared-prefix-{name}"]
    short = compare.WORKLOADS["shared-prefix"]
    assert len(prompts) == len(short) == 32
    pre = prompts[0][: -len(compare.PROMPTS[0])]
    assert [pre + q for q in compare.PROMPTS] == prompts
    # the 16 rules, then `extra` more, numbered on; the rest word for word
    rules = re.findall(r"^(\d+)\. (.+)$", pre, re.M)
    assert [int(n) for n, _ in rules] == list(range(1, 17 + extra))
    assert [r for _, r in rules] == compare._RULES + long_prefix.MORE_RULES[:extra]
    cut = "".join(f"\n{n}. {r}" for n, r in rules[16:])
    assert pre.replace(cut, "") == compare.SHARED_PREFIX


def test_no_rule_repeats():
    every = compare._RULES + long_prefix.MORE_RULES
    assert len({r.lower() for r in every}) == len(every)


@pytest.mark.parametrize("extra", [0, -1, len(long_prefix.MORE_RULES) + 1])
def test_a_prefix_length_out_of_range_is_refused(extra):
    with pytest.raises(ValueError):
        long_prefix.longer(compare.SHARED_PREFIX, compare._RULES, extra)
    with pytest.raises(ValueError):
        long_prefix.longer("no rules", compare._RULES, 1)


def test_the_pool_holds_every_prompt_and_vllms_context_does_too():
    for length, (lo, hi) in s.PROMPT_RANGE.items():
        assert lo < hi <= compare.PROMPT_TOKENS[s.LENGTHS[length]]
        assert hi + s.TOKENS <= 2048


# --- the launches -------------------------------------------------------------


def _args():
    return compare.parse_args(
        ["--servers", "vllm", "--engine", "paged_fused_graph_compiled"]
    )


def test_tuned_vllm_differs_from_vllm_only_by_its_guides_flags():
    a = _args()
    plain = compare.server_spec("vllm", a, 32)
    tuned = compare.server_spec("vllm_tuned", a, 32)
    assert (plain.name, tuned.name) == (s.PLAIN, s.TUNED)
    assert plain.request_extra == tuned.request_extra == {"repetition_penalty": 1.0}
    mem = ["--gpu-memory-utilization", "0.85"]
    i = plain.cmd.index(mem[0])
    assert plain.cmd[i : i + 2] == mem
    assert tuned.cmd == plain.cmd[:i] + list(compare.VLLM_TUNED) + plain.cmd[i + 2 :]
    assert compare.VLLM_TUNED == (
        "--performance-mode",
        "throughput",
        "--max-num-batched-tokens",
        "16384",
    )


def test_the_scorer_names_the_server_that_runs():
    spec = compare.server_spec("nanoserve_prefix_default", _args(), 32)
    assert spec.name == s.OURS and "--prefix-cache" in spec.cmd
    assert "NANOSERVE_FUSED_ATTN" not in spec.env


# --- the repro part and the wrapper -------------------------------------------


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _compares(monkeypatch, tmp_path, env):
    for k, v in {"NANOSERVE_PARTS": "long_prefix", **env}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("NANOSERVE_OUT", str(tmp_path / "o"))
    m = _load("repro_t4")
    got = []
    monkeypatch.setattr(m.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(m, "compare", lambda *a: got.append(a) or 0)
    assert m.main() == 0
    return got


@pytest.mark.parametrize("mode", ["rehearsal", "scored"])
def test_the_part_runs_what_the_wrapper_asks_for(monkeypatch, tmp_path, mode):
    w = _load("kaggle_long_prefix")
    got = _compares(monkeypatch, tmp_path, w.MODES[mode])
    first = [
        (f"long_{n}_vllm_first", "vllm vllm_tuned nanoserve_prefix_default", wl)
        for n, wl in s.LENGTHS.items()
    ]
    second = [
        (f"long_{n}_nanoserve_first", "nanoserve_prefix_default vllm_tuned vllm", wl)
        for n, wl in reversed(s.LENGTHS.items())
    ]
    want, runs = (first, 2) if mode == "rehearsal" else (first + second, s.RUNS)
    assert got == [
        (
            name,
            servers,
            "paged_fused_graph_compiled",
            f"--workload {wl} --concurrency 32 --runs {runs}",
        )
        for name, servers, wl in want
    ]
    for _, servers, engine, extra in got:
        compare.parse_args(
            ["--servers", *servers.split(), "--engine", engine, *extra.split()]
        )
    if mode == "scored":
        assert {g[0] for g in got} == {n for n in s.names() if re.search("first$", n)}


def test_the_part_alone_runs_what_the_scorer_wants(monkeypatch, tmp_path):
    for k in ("NANOSERVE_LONG_ORDERS", "NANOSERVE_LONG_RUNS"):
        monkeypatch.delenv(k, raising=False)
    got = _compares(monkeypatch, tmp_path, {})
    assert len(got) == 6 and all(g[3].endswith(f"--runs {s.RUNS}") for g in got)


def test_the_wrapper_shares_the_prefix_wrappers_stop_code():
    """tests/test_prefix_ceiling_t4.py covers the stop, the clone and main;
    this one differs by the mode alone."""

    def tail(name):
        text = (ROOT / "scripts" / f"{name}.py").read_text()
        return text[text.index("def remove_venv() -> None:") :]

    mine = tail("kaggle_long_prefix")
    check = (
        "    if MODE not in MODES:\n"
        '        raise SystemExit(f"MODE must be rehearsal or scored, got {MODE!r}")\n'
    )
    assert mine.count(check) == 1 and mine.count(" **MODES[MODE],") == 1
    mine = mine.replace(check, "").replace(" **MODES[MODE],", "")
    assert mine == tail("kaggle_prefix_ceiling_t4")


@pytest.mark.parametrize("mode, cap", [("rehearsal", 2880), ("scored", 5400)])
def test_the_wrappers_environment_and_cap(monkeypatch, mode, cap):
    monkeypatch.setenv("NANOSERVE_LONG_MODE", mode)
    monkeypatch.setenv("NANOSERVE_FUSED_ATTN", "0")
    w = _load("kaggle_long_prefix")
    env = w.run_env(SHA)
    assert w.SESSION_S == cap
    assert env["NANOSERVE_PARTS"] == "setup,cuda,long_prefix"
    assert env["NANOSERVE_CUDA_TESTS"] == "tests/test_fused_rope_attention.py"
    assert "NANOSERVE_FUSED_ATTN" not in env
    assert {k: env[k] for k in w.MODES[mode]} == w.MODES[mode]
    monkeypatch.setattr(w, "SHA", SHA)
    monkeypatch.setattr(w, "MODE", "__MODE__")
    with pytest.raises(SystemExit, match="MODE must be"):
        w.main()


# --- the scorer ---------------------------------------------------------------


def _run(tps, tpot, prompt_tokens, sha="x"):
    return {
        "tokens_per_s": tps,
        "tpot_p50_ms": tpot,
        "ttft_p50_ms": 200.0,
        "errors": 0,
        "gpu_during": {"sm_mhz_mean": 1200.0},
        "samples": [
            {
                "prompt_id": i % 32,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": 128,
                "error": None,
                "text_sha": sha,
            }
            for i in range(64)
        ],
    }


# per length: nanoserve's and vLLM's tokens a second and median ms a token
RATES = {
    "300": (1230.0, 24.5, 1110.0, 27.5),
    "800": (1040.0, 29.5, 830.0, 38.0),
    "1500": (840.0, 37.0, 600.0, 53.0),
}


def _cell(server, tps, tpot, tokens):
    cmd = ["python"]
    if server == s.TUNED:
        cmd += compare.VLLM_TUNED
    ours = server == s.OURS
    return {
        "server": server,
        "concurrency": 32,
        "cmd": cmd + (["--prefix-cache"] if ours else []),
        "request_extra": {} if ours else {"repetition_penalty": 1.0},
        "server_info": {**s.INFO, "graph_prefill": [[1, 16]]} if ours else None,
        "runs": [_run(tps + d, tpot, tokens) for d in (-2.0, 0.0, 2.0)],
    }


def _session(rates=RATES, tuned_gain=5.0):
    files = {
        "setup.result": {
            "sha": SHA,
            "dirty": "",
            "rc_checkout": 0,
            "rc_sync": 0,
            "rc_vllm": 0,
            "nvidia_smi": "Tesla T4, 15360 MiB",
            "vllm": "0.34.0 2.14.0+cu130",
        },
        "cuda.result": {"rc": 0},
    }
    for n, wl in s.LENGTHS.items():
        ours, tpot, vllm, vtpot = rates[n]
        tokens = s.PROMPT_RANGE[n][0]
        for o in s.ORDERS:
            files[f"long_{n}_{o}.result"] = {"rc": 0}
            files[f"long_{n}_{o}"] = {
                "complete": True,
                "args": {"workload": wl},
                "cells": [
                    _cell(s.PLAIN, vllm, vtpot, tokens),
                    _cell(s.TUNED, vllm + tuned_gain, vtpot, tokens),
                    _cell(s.OURS, ours, tpot, tokens),
                ],
            }
    return files


def _runs(files, name, server):
    return s.cell_of(files[name], server)["runs"]


def test_a_session_as_predicted_meets_every_item():
    out = s.score(_session(), SHA)
    assert out["faults"] == [] and out["verdict"] == "met"
    assert list(out["items"].values()) == [True] * 6 and out["items_held"] == 6
    c = out["cells"]["1500"]["vllm_first"]
    # against the faster launch, not the plain one
    assert c["opponent"] == "vllm_tuned"
    assert c["ratio"] == pytest.approx(840 / 605)
    assert c["same_text_with_vllm"] == c["prompts"] == 32
    assert out["growth"]["vllm_first"] == {
        "nanoserve_ms": pytest.approx(12.5),
        "vllm_ms": pytest.approx(25.5),
    }


def test_the_opponent_is_plain_vllm_when_that_is_faster():
    c = s.score(_session(tuned_gain=-5.0), SHA)["cells"]["1500"]["vllm_first"]
    assert c["opponent"] == "vllm" and c["ratio"] == pytest.approx(840 / 600)


def _with(n, ours=None, tpot=None):
    r = dict(RATES)
    a = list(r[n])
    a[0] = a[0] if ours is None else ours
    a[1] = a[1] if tpot is None else tpot
    return r | {n: tuple(a)}


@pytest.mark.parametrize(
    "n, item, ratio, held",
    [
        ("1500", "2_primary", 1.2001, True),
        ("1500", "2_primary", 1.1999, False),
        ("800", "3_at_800", 1.1201, True),
        ("800", "3_at_800", 1.1199, False),
        ("800", "3_at_800", 1.3499, True),
        ("800", "3_at_800", 1.3501, False),
        ("300", "4_at_300", 1.0501, True),
        ("300", "4_at_300", 1.0499, False),
        ("300", "4_at_300", 1.1599, True),
        ("300", "4_at_300", 1.1601, False),
    ],
)
def test_the_band_edges(n, item, ratio, held):
    vllm = RATES[n][2] + 5.0
    out = s.score(_session(_with(n, ours=ratio * vllm)), SHA)
    assert out["items"][item] is held
    assert out["verdict"] == ("met" if out["items"]["2_primary"] else "missed")


@pytest.mark.parametrize("order", s.ORDERS)
@pytest.mark.parametrize("server", [s.PLAIN, s.TUNED])
def test_the_primary_needs_ranges_apart_in_each_order(order, server):
    """One run of either vLLM as fast as nanoserve's slowest is a miss, even
    when the means stay 1.20x apart."""
    f = _session()
    runs = _runs(f, f"long_1500_{order}", server)
    slowest = 838.0
    runs[0]["tokens_per_s"] = slowest
    out = s.score(f, SHA)
    assert min(x["ratio"] for x in out["cells"]["1500"].values()) >= 1.20
    assert out["items"]["2_primary"] is False and out["verdict"] == "missed"
    runs[0]["tokens_per_s"] = slowest - 0.1
    assert s.score(f, SHA)["verdict"] == "met"


@pytest.mark.parametrize("order", s.ORDERS)
def test_the_primary_needs_the_ratio_in_each_order(order):
    f = _session()
    for r in _runs(f, f"long_1500_{order}", s.OURS):
        r["tokens_per_s"] -= 120
    out = s.score(f, SHA)
    assert out["verdict"] == "missed"
    other = next(o for o in s.ORDERS if o != order)
    assert out["cells"]["1500"][other]["ratio"] > 1.20


def test_the_lower_band_edge_and_an_equal_growth_hold():
    f = _session(RATES | {"800": (560.0, 29.5, 500.0, 38.0)}, tuned_gain=-5.0)
    out = s.score(f, SHA)
    assert {c["ratio"] for c in out["cells"]["800"].values()} == {1.12}
    assert out["items"]["3_at_800"] is True
    rates = {
        "300": (1230.0, 20.0, 1110.0, 20.0),
        "1500": (840.0, 30.0, 600.0, 35.0),
    }
    assert s.score(_session(RATES | rates), SHA)["items"]["6_growth"] is True


def test_an_equal_ratio_is_not_wider():
    f = _session(RATES | {"800": (840.0, 29.5, 600.0, 38.0)})
    out = s.score(f, SHA)
    assert len({c["ratio"] for n in ("800", "1500") for c in out["cells"][n].values()}) == 1  # fmt: skip
    assert out["items"]["5_longer_is_wider"] is False


def test_exactly_the_target_is_met():
    f = _session(_with("1500", ours=720.0), tuned_gain=-5.0)
    out = s.score(f, SHA)
    assert {c["ratio"] for c in out["cells"]["1500"].values()} == {1.2}
    assert out["verdict"] == "met"


@pytest.mark.parametrize("order", s.ORDERS)
@pytest.mark.parametrize(
    "n, item, tps, tpot",
    [
        ("800", "3_at_800", 1.36 * 835, None),
        ("300", "4_at_300", 1.17 * 1115, None),
        ("800", "5_longer_is_wider", 1.0 * 835, None),
        ("1500", "6_growth", None, 45.0),
    ],
)
def test_one_order_alone_fails_an_item(order, n, item, tps, tpot):
    f = _session()
    for r in _runs(f, f"long_{n}_{order}", s.OURS):
        r["tokens_per_s"] = tps or r["tokens_per_s"]
        r["tpot_p50_ms"] = tpot or r["tpot_p50_ms"]
    out = s.score(f, SHA)
    assert out["items"][item] is False and out["verdict"] == "met"


def test_growth_is_measured_against_the_smaller_vllm_time():
    """The launch with the lower median, whichever it is at each length."""
    f = _session()
    for o in s.ORDERS:
        for r in _runs(f, f"long_1500_{o}", s.PLAIN):
            r["tpot_p50_ms"] = 60.0
        for r in _runs(f, f"long_300_{o}", s.TUNED):
            r["tpot_p50_ms"] = 31.0
    got = s.score(f, SHA)["growth"]
    assert [g["vllm_ms"] for g in got.values()] == [pytest.approx(25.5)] * 2


def test_the_text_count_is_of_prompts_with_a_text_in_common():
    f = _session()
    for r in _runs(f, "long_1500_vllm_first", s.OURS):
        for x in r["samples"]:
            if x["prompt_id"] < 5:
                x["text_sha"] = "other"
    c = s.score(f, SHA)["cells"]["1500"]
    assert c["vllm_first"]["same_text_with_vllm"] == 27
    assert c["nanoserve_first"]["same_text_with_vllm"] == 32
    assert c["vllm_first"]["same_text_vllm_tuned"] == 32


def test_longer_is_wider_needs_every_step():
    flat = s.score(_session(_with("800", ours=1.45 * 835)), SHA)
    assert flat["items"]["5_longer_is_wider"] is False and flat["verdict"] == "met"
    low = s.score(_session(_with("800", ours=1.0 * 835)), SHA)
    assert low["items"]["5_longer_is_wider"] is False


@pytest.mark.parametrize(
    "tpot, held", [(41.4, True), (41.6, False), (24.0, False)]
)  # vLLM grows 25.5 ms: nanoserve may grow 17, and must grow
def test_the_growth_rule(tpot, held):
    out = s.score(_session(_with("1500", tpot=tpot)), SHA)
    assert out["items"]["6_growth"] is held


def _set(path, value):
    def do(f):
        d = f
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = value

    return do


X = "long_1500_nanoserve_first"
FAULTS = {
    "another commit": _set(("setup.result", "sha"), "e" * 40),
    "dirty tree": _set(("setup.result", "dirty"), " M x"),
    "setup failed": _set(("setup.result", "rc_vllm"), 1),
    "another GPU": _set(("setup.result", "nvidia_smi"), "NVIDIA L4, 23034 MiB"),
    "another vLLM": _set(("setup.result", "vllm"), "0.34.00 x"),
    "GPU tests": _set(("cuda.result", "rc"), 1),
    "a part failed": _set((f"{X}.result", "rc"), 124),
    "cut short": _set((X, "complete"), False),
    "missing": _set((X,), {}),
    "another workload": _set((X, "args", "workload"), "shared-prefix"),
    "tuned untuned": _set((X, "cells", 1, "cmd"), ["python"]),
    "plain tuned": _set((X, "cells", 0, "cmd"), list(compare.VLLM_TUNED)),
    "no vLLM cache": _set(
        (X, "cells", 0, "cmd"), ["python", "--no-enable-prefix-caching"]
    ),
    "penalty": _set((X, "cells", 0, "request_extra"), {}),
    "no cache flag": _set((X, "cells", 2, "cmd"), ["python"]),
    "old kernel": _set((X, "cells", 2, "server_info", "fused_attn"), "0"),
    "eager prefill": _set((X, "cells", 2, "server_info", "graph_prefill"), None),
    "two runs": _set((X, "cells", 2, "runs"), [_run(840.0, 37.0, 1508)] * 2),
    "four runs": _set((X, "cells", 2, "runs"), [_run(840.0, 37.0, 1508)] * 4),
    "63 requests": lambda f: _runs(f, X, s.PLAIN)[1]["samples"].pop(),
    "another Tesla": _set(("setup.result", "nvidia_smi"), "Tesla P100-PCIE-16GB"),
    "half tuned": _set((X, "cells", 1, "cmd"), list(compare.VLLM_TUNED[:2])),
    "no exit code": _set((f"{X}.result",), {}),
    "no cell": _set((X, "cells", 1, "server"), "vllm/other"),
    "error": _set((X, "cells", 0, "runs", 1, "errors"), 1),
    "short answer": _set(
        (X, "cells", 0, "runs", 1, "samples", 5, "completion_tokens"), 127
    ),
    "short prompt": _set(
        (X, "cells", 0, "runs", 1, "samples", 5, "prompt_tokens"), 1507
    ),
    "long prompt": _set(
        (X, "cells", 0, "runs", 1, "samples", 5, "prompt_tokens"), 1517
    ),
}


@pytest.mark.parametrize("name", FAULTS)
def test_a_session_with_a_fault_is_void(name):
    f = copy.deepcopy(_session())
    assert s.faults(f, SHA) == []
    FAULTS[name](f)
    out = s.score(f, SHA)
    assert out["verdict"] == "void" and out["faults"], name
    assert out["items"] == {"1_complete": False}


@pytest.mark.parametrize("name", [n for n in s.names() if n.endswith("first")])
def test_the_text_floor_holds_in_every_cell(name):
    """16 of 32 prompts with a text in common score; 15 void the session."""
    for shared, verdict in ((16, "met"), (15, "void")):
        f = _session()
        for r in _runs(f, name, s.OURS):
            for x in r["samples"]:
                if x["prompt_id"] >= shared:
                    x["text_sha"] = "other"
        out = s.score(f, SHA)
        assert out["verdict"] == verdict, shared
    assert out["faults"] == [f"{name}: 15 prompts share a text with vLLM"]


@pytest.mark.parametrize("server, verdict", [(s.PLAIN, "void"), (s.TUNED, "met")])
def test_the_text_floor_is_against_the_usual_launch(server, verdict):
    f = _session()
    for r in _runs(f, X, server):
        for x in r["samples"]:
            x["text_sha"] = "other"
    assert s.score(f, SHA)["verdict"] == verdict


@pytest.mark.parametrize("gone", [None, ""])
def test_missing_text_hashes_are_not_a_match(gone):
    f = _session()
    for server in s.SERVERS:
        for r in _runs(f, X, server):
            for x in r["samples"]:
                x["text_sha"] = gone
    assert s.faults(f, SHA) == [f"{X}: 0 prompts share a text with vLLM"]
    for r in _runs(f, X, s.PLAIN):
        for x in r["samples"]:
            del x["text_sha"]
    assert s.score(f, SHA)["verdict"] == "void"


@pytest.mark.parametrize("server", s.SERVERS)
@pytest.mark.parametrize("samples", [None, [], "no key"])
def test_a_run_without_samples_is_void(server, samples):
    f = _session()
    for r in _runs(f, X, server):
        r["samples"] = samples
        if samples == "no key":
            del r["samples"]
    assert s.score(f, SHA)["verdict"] == "void"


def test_the_floor_sits_below_what_the_earlier_session_matched():
    got = []
    for o in s.ORDERS:
        p = ROOT / f"results/repro_t4_fused/headline_fused_{o}.json"
        cells = {
            c["server"]: c["runs"]
            for c in json.loads(p.read_text())["cells"]
            if c["concurrency"] == 32
        }
        assert set(cells) == {s.PLAIN, s.OURS.removesuffix("+prefill_first+skip_idle")}
        got.append(s.same_first_text(*cells.values()))
    assert sorted(got) == [31, 32] and s.TEXT_FLOOR == 16


def test_every_info_field_is_checked():
    for k in s.INFO:
        f = _session()
        s.cell_of(f[X], s.OURS)["server_info"][k] = "other"
        assert s.faults(f, SHA) == [f"{X} {s.OURS}: {k}='other'"]


def test_the_scorer_reads_a_directory(tmp_path, capsys):
    files = _session()
    assert sorted(files) == sorted(s.names())
    for name, obj in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(obj))
    out = tmp_path / "summary.json"
    assert s.main([str(tmp_path), "--sha", SHA, "--out", str(out)]) == 0
    got = json.loads(out.read_text())
    assert got["verdict"] == "met" and got["sha"] == SHA
    assert json.loads(capsys.readouterr().out) == got
    (tmp_path / f"{X}.json").write_text("{cut")
    s.main([str(tmp_path), "--sha", SHA])
    assert json.loads(capsys.readouterr().out)["verdict"] == "void"


# --- the doc ------------------------------------------------------------------


def test_the_doc_states_the_scorers_rules():
    doc = " ".join(DOC.read_text().split())
    assert (s.PRIMARY, s.TARGET, s.GROWTH, s.RUNS) == ("1500", 1.20, 1.5, 3)
    assert s.BANDS == {"300": (1.05, 1.16), "800": (1.12, 1.35)}
    for text in (
        "**The primary claim, at about 1,500 tokens.** At least 1.20x in both orders",
        "nanoserve's slowest run is faster than the fastest run of either vLLM",
        "the ratio is 1.12 to 1.35 in both orders",
        "it is 1.05 to 1.16 in both orders",
        "at least 1.5 times as much as nanoserve's, in both orders",
        "every cell present with 3 clean runs",
        "one preamble of 317, 795 or 1,495 tokens",
        "16,384 batched tokens",
        f"the same text for at least {s.TEXT_FLOOR} of the 32 prompts",
    ):
        assert text in doc, text


def _tpot(stem, server):
    """A server's median ms a token at 32 requests, meaned over the runs of
    every order it ran in (the order is in the file's name)."""
    v = []
    for p in sorted((ROOT / "results").glob(f"{stem}.json")):
        for c in json.loads(p.read_text())["cells"]:
            if c["server"] == server and c["concurrency"] == 32:
                v.append([r["tpot_p50_ms"] for r in c["runs"]])
    assert v, (stem, server)
    return sum(map(sum, v)) / sum(map(len, v))


def test_the_docs_earlier_figures_are_the_committed_ones():
    ours = "nanoserve/paged_fused_graph_compiled"
    grew = {}
    for name, short in (
        ("plain_t4", "plain_t4_short_*_first"),
        ("gprefill_t4", "gprefill_t4_short_*vllm*"),
    ):
        shared = f"{name}_shared_*_first"
        grew[name] = (
            f"{_tpot(shared, 'vllm/cuda') - _tpot(short, 'vllm/cuda'):.1f}",
            f"{_tpot(shared, ours + '+prefix') - _tpot(short, ours):.1f}",
        )
    assert grew == {"plain_t4": ("6.9", "3.3"), "gprefill_t4": ("7.5", "3.6")}
    doc = " ".join(DOC.read_text().split())
    assert (
        "grew 6.9 ms (results/plain_t4) and 7.5 ms (results/gprefill_t4) for "
        "vLLM, against 3.3 and 3.6 ms for nanoserve"
    ) in doc
    s2 = json.loads((ROOT / "results/prefix_ceiling_t4/s2/summary.json").read_text())
    k = s2["kernel_ceiling"]
    unshared = s2["sharing"]["unshared_ms"] - k["ctx80_ms"]
    assert f"{unshared:.2f} ms unshared and {k['ms']:.2f} ms when" in doc
    steps = []
    for n in (1, 2):
        f = ROOT / f"results/prefix_ceiling_t4/s{n}/session/stepprof_f1.json"
        at = {
            r["ctx_tokens"]: r["step_ms_mean"]
            for r in json.loads(f.read_text())["results"]
            if r["B"] == 32
        }
        steps.append(at[396] - at[80])
    assert f"grew {steps[0]:.1f} and {steps[1]:.1f} ms over the same span" in doc


# --- exact output behind a long prefix ----------------------------------------


@pytest.mark.parametrize("engine", ["paged_fused_graph", "paged_fused_graph_compiled"])
def test_a_1500_token_prefix_keeps_the_output_exact(engine):
    """The served configuration over the tiny model: 1,500 shared tokens, more
    requests than slots, against the same prompts served one at a time by the
    naive engine."""
    from server.engine import ENGINES
    from server.request import Request, SamplingParams
    from tests.tiny import tiny_runner

    m = tiny_runner()
    pre = compare.WORKLOADS["shared-prefix-1500"][0][:1500]
    ids = [m.encode(f"{pre} {i}{q}") for i, q in enumerate(compare.PROMPTS[:12])]
    assert all(1500 < len(p) < 1900 for p in ids)
    sp = SamplingParams(max_tokens=12, temperature=0.0, ignore_eos=True)

    def naive(p):
        logits, kv, cur = m.prefill(p)
        toks = [int(logits.argmax())]
        while len(toks) < 12:
            logits, kv, cur = m.decode(toks[-1], kv, cur)
            toks.append(int(logits.argmax()))
        return toks

    eng = ENGINES[engine](m, max_batch=8, num_blocks=1100, prefix_cache=True)
    done = threading.Semaphore(0)
    eng.on_finish = lambda req: done.release()
    reqs = [Request(i, "", sp, prompt_ids=list(p)) for i, p in enumerate(ids)]
    eng.start()
    try:
        eng.submit(reqs[0])  # as the warm-up does: the prefix is cached from here
        assert done.acquire(timeout=60)
        for r in reqs[1:]:
            eng.submit(r)
        assert all(done.acquire(timeout=60) for _ in reqs[1:])
    finally:
        eng.stop()
    got = [r.output_tokens for r in reqs]
    assert got == [naive(p) for p in ids] and len({tuple(g) for g in got}) > 1
    # every later request took the whole 1,500-token prefix from the cache
    assert reqs[0].cached_tokens == 0
    assert all(r.cached_tokens >= 1488 for r in reqs[1:])
