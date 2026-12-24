"""The in-process local-argmax session (docs/tp_argmax_alt_t4.md): the module
(bench/tp_argmax_alt.py), its scorer (bench/tp_argmax_alt_summary.py) and
the Kaggle kernel script (scripts/kaggle_tp_argmax_alt.py)."""

from __future__ import annotations

import copy
import datetime
import hashlib
import importlib.util
import json
import pathlib
import statistics

import pytest

from bench import tp_argmax_alt as alt
from bench import tp_argmax_alt_summary as s

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "kaggle_tp_argmax_alt.py"
DOC_PATH = ROOT / "docs" / "tp_argmax_alt_t4.md"


def _script():
    spec = importlib.util.spec_from_file_location("kaa", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# --- the steadiness rule -------------------------------------------------------

T = datetime.datetime(2026, 12, 24, 1, 0, 0)


def stamp(dt: datetime.datetime) -> str:
    return dt.strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]


def temps(seconds: int, f, end=T, gpus=2, power=lambda g, k: 60.0):
    """One row per GPU per second for `seconds` up to end; f(gpu, k) the
    temperature k seconds before end, power(gpu, k) its power."""
    rows = []
    for k in range(seconds, -1, -1):
        for g in range(gpus):
            ts = stamp(end - datetime.timedelta(seconds=k))
            rows.append((ts, g, f(g, k), power(g, k)))
    return rows


def test_steady_holds_inside_the_range():
    rows = temps(90, lambda g, k: 80.0 + (k % 5))  # 80..84: range 4
    r = alt.steady(rows, stamp(T), 60, 4.0, 45)
    assert r["ok"] and r["gpus"]["0"] == {
        "n": 61,
        "min": 80.0,
        "max": 84.0,
        "power_mean": 60.0,
    }


def test_steady_needs_the_gpus_busy():
    """A steady temperature through an idle stretch (a reload at 64 to 68 C,
    as session 1's gpu.csv shows) is not steady under load."""
    idle = temps(90, lambda g, k: 66.0, power=lambda g, k: 28.0)
    assert alt.steady(idle, stamp(T), 60, 4.0, 45)["ok"]  # the rule without power
    r = alt.steady(idle, stamp(T), 60, 4.0, 45, 40.0)
    assert not r["ok"] and r["gpus"]["1"]["power_mean"] == 28.0
    # one GPU busy, the other not
    half = temps(90, lambda g, k: 80.0, power=lambda g, k: 60.0 if g == 0 else 35.0)
    assert not alt.steady(half, stamp(T), 60, 4.0, 45, 40.0)["ok"]
    # a mean of exactly 40 W holds; samples outside the window do not count
    edge = temps(200, lambda g, k: 80.0, power=lambda g, k: 40.0 if k <= 60 else 10.0)
    assert alt.steady(edge, stamp(T), 60, 4.0, 45, 40.0)["ok"]
    assert not alt.steady(edge, stamp(T), 60, 4.0, 45, 40.01)["ok"]


def test_steady_fails_past_the_range_or_short_of_samples():
    rows = temps(90, lambda g, k: 80.0 + (k % 6))  # range 5
    assert not alt.steady(rows, stamp(T), 60, 4.0, 45)["ok"]
    # one GPU warming: 0.1 C a second over the window is 6 C
    rows = temps(90, lambda g, k: 80.0 - (0.1 * k if g == 1 else 0))
    r = alt.steady(rows, stamp(T), 60, 4.0, 45)
    assert not r["ok"] and r["gpus"]["0"]["max"] == r["gpus"]["0"]["min"]
    rows = temps(30, lambda g, k: 80.0)  # 31 samples
    assert not alt.steady(rows, stamp(T), 60, 4.0, 45)["ok"]
    assert not alt.steady(temps(90, lambda g, k: 80.0, gpus=1), stamp(T), 60, 4, 45)[
        "ok"
    ]
    assert not alt.steady([], stamp(T), 60, 4.0, 45)["ok"]


def test_steady_reads_only_the_last_window():
    # hot and climbing until 61 s ago, flat since
    rows = temps(200, lambda g, k: 80.0 if k <= 60 else 40.0 + k / 10)
    assert alt.steady(rows, stamp(T), 60, 4.0, 45)["ok"]
    assert not alt.steady(rows, stamp(T), 70, 4.0, 45)["ok"]


def test_read_smi_skips_what_it_cannot_parse(tmp_path):
    p = tmp_path / "gpu.csv"
    p.write_text(
        "2026/12/24 01:00:00.100, 0, 1200, 5000, 60.1, 79, 0x0, P0\n"
        "garbage\n"
        "2026/12/24 01:00:00.140, 1, 1180, 5000, 61.0, 81, 0x0, P0\n"
        "2026/12/24 01:00:01.1"
    )
    assert alt.read_smi(str(p)) == [
        ("2026/12/24 01:00:00.100", 0, 79.0, 60.1),
        ("2026/12/24 01:00:00.140", 1, 81.0, 61.0),
    ]
    assert alt.read_smi(None) == [] and alt.read_smi(str(tmp_path / "no")) == []


def test_the_measured_order():
    assert alt.order(2) == list("ABABA")
    assert alt.order(12) == s.ORDER and s.ORDER.count("B") == s.BLOCKS == 12
    a = alt.parse_args(["--out", "x"])
    assert a.blocks == s.BLOCKS and a.max_tokens == s.MAX_TOKENS
    assert a.window_steps == s.WINDOW_STEPS
    assert (a.warm_min_s, a.warm_max_s, a.steady_window_s, a.steady_range_c) == (
        240.0,
        900.0,
        60.0,
        4.0,
    )
    assert a.steady_min_power_w == 40.0 and a.fail_after_passes == 0


def test_the_clean_steps_of_a_pass():
    a = alt.parse_args(["--out", "x"])
    c = alt.PassClock(a, False, lambda: None).clean(s.MAX_TOKENS - 1)
    assert c == list(range(5, 35)) + list(range(65, 126))
    assert len(c) == s.CLEAN_STEPS


# --- two CPU processes -----------------------------------------------------------


def _run(tmp_path, monkeypatch, smi=None, blocks=2, warm_max="0", extra=(), rc=0):
    monkeypatch.setenv("NANOSERVE_TP_LOCAL_ARGMAX", "1")
    out = tmp_path / "alt.json"
    argv = [
        "--tiny", "--device", "cpu", "--batch", "4", "--max-tokens", "12",
        "--window-start", "3", "--window-steps", "4", "--clean-skip", "1",
        "--clean-gap", "1", "--blocks", str(blocks), "--warm-min-s", "0",
        "--warm-max-s", warm_max, "--timeout", "300", "--out", str(out),
        "--partial-dir", str(tmp_path / "partial"),
    ]  # fmt: skip
    if smi:
        argv += ["--smi-csv", str(smi)]
    assert alt.main(argv + list(extra)) == rc
    return json.loads(out.read_text()) if rc == 0 else None


def test_two_ranks_alternate_the_arm_per_pass(tmp_path, monkeypatch):
    d = _run(tmp_path, monkeypatch, blocks=3)
    r0, r1 = d["ranks"]["0"], d["ranks"]["1"]
    assert d["exitcodes"] == [0, 0] and r1["mismatches"] == 0
    assert r0["local_argmax"] is True
    assert r0["lm_head"] == r1["lm_head"] == ["LocalArgmaxHead", [129, 64]]
    plan = r0["plan"]
    # one warm-up pass (no sampler: never steady, stops at --warm-max-s 0)
    assert [p["phase"] for p in plan] == ["warm"] + ["measure"] * 7
    assert [p["arm"] for p in plan if p["phase"] == "measure"] == list("ABABABA")
    assert r0["warm"]["steady"] is False and r0["warm"]["passes"] == 1
    assert all(p["tokens_equal_first"] for p in plan)
    assert {p["tokens_sha"] for p in plan} == {alt.tokens_sha(r0["tokens"])}
    for p in plan:
        # no CUDA graphs on CPU, so no replays of either recording
        assert p["ids_steps"] == (11 if p["arm"] == "B" else 0)
        assert p["graph_steps"] == p["alt_steps"] == 0
    for r in (r0, r1):
        assert len(r["passes"]) == len(plan)
        for p, q in zip(plan, r["passes"], strict=True):
            b = p["arm"] == "B"
            # every step of the pass in its arm, on the worker too
            assert q["steps"] == 11 and q["arms"] == [b]
            assert q["ids_steps"] == (11 if b else 0)
            assert q["window"]["steps"] == 4 and len(q["window"]["busy_ms"]) == 4
            # steps 1 and 8, 9: the clean steps of 11 with the window at 3..6
            assert len(q["clean_wall_ms"]) == 3
    assert len(r0["tokens"]) == 4
    # what each rank wrote between passes rebuilds what it returned
    part = alt.read_partial(str(tmp_path / "partial"))
    assert part["0"]["plan"] == plan and part["0"]["checks"] == r0["warm"]["checks"]
    assert part["0"]["passes"] == r0["passes"] and part["1"]["passes"] == r1["passes"]
    assert part["1"]["plan"] == [] and part["1"]["checks"] == []
    for q in r0["passes"] + r1["passes"]:
        assert q["rss_mb"] > 0
        # no CUDA kernels on CPU; the fields are there
        assert q["window"]["kernel_counts"] == {}
        assert q["window"]["step_kernels"] == [0, 0, 0, 0]


def test_a_run_cut_short_keeps_its_passes(tmp_path, monkeypatch):
    """Rank 0 fails after its third pass: no alt.json, but both ranks' three
    passes are on disk, and a stale file from an earlier run is gone."""
    (tmp_path / "partial").mkdir()
    stale = tmp_path / "partial" / "alt.rank1.partial.jsonl"
    stale.write_text('{"rank": 1, "pass": 99, "record": {"pass": 99}, "plan": null}\n')
    _run(tmp_path, monkeypatch, blocks=3, extra=["--fail-after-passes", "3"], rc=1)
    assert not (tmp_path / "alt.json").exists()
    part = alt.read_partial(str(tmp_path / "partial"))
    assert [p["pass"] for p in part["0"]["plan"]] == [0, 1, 2]
    assert [p["arm"] for p in part["0"]["plan"]] == ["A", "A", "B"]
    assert [q["pass"] for q in part["0"]["passes"]] == [0, 1, 2]
    assert [q["pass"] for q in part["1"]["passes"]] == [0, 1, 2]
    assert [q["arms"] for q in part["1"]["passes"]] == [[False], [False], [True]]
    # a half-written last line is skipped
    with open(stale, "a") as f:
        f.write('{"rank": 1, "pass": 3, "rec')
    assert len(alt.read_partial(str(tmp_path / "partial"))["1"]["passes"]) == 3


def test_the_profiler_starts_a_step_before_the_window(monkeypatch):
    """The profiler's start-up wait falls on step window_start - 1, which is
    in neither the window nor the clean steps."""
    import torch

    a = alt.parse_args(["--out", "x", "--window-start", "5", "--window-steps", "3"])
    seen = []

    class Prof:
        def __init__(self, **kw):
            pass

        def __enter__(self):
            seen.append(("start", len(clock.passes[-1]["steps"])))
            return self

        def __exit__(self, *e):
            seen.append(("stop", len(clock.passes[-1]["steps"])))

        def events(self):
            return []

    monkeypatch.setattr(torch.profiler, "profile", Prof)
    clock = alt.PassClock(a, False, lambda: None)
    clock.passes.append({"steps": [], "t0": 0.0})
    for _ in range(12):
        clock.timed(lambda: None, False)
    assert seen == [("start", 4), ("stop", 8)]
    c = clock.clean(127)
    assert 4 not in c and not set(range(5, 8)) & set(c)
    assert clock.passes[-1]["window"]["steps"] == 0  # no events from the fake


def test_arm_a_is_the_switch_off_engine_token_for_token(tmp_path, monkeypatch):
    """Arm A in the alternating process makes the same tokens as a process
    with the switch off (bench.tp_stepprof, same prompts), and so does B."""
    from bench import tp_stepprof

    d = _run(tmp_path, monkeypatch, blocks=1)
    monkeypatch.setenv("NANOSERVE_TP_LOCAL_ARGMAX", "0")
    out = tmp_path / "off.json"
    assert (
        tp_stepprof.main(
            [
                "--tiny",
                "--device",
                "cpu",
                "--batch",
                "4",
                "--max-tokens",
                "12",
                "--window-start",
                "3",
                "--window-steps",
                "4",
                "--out",
                str(out),
                "--timeout",
                "300",
            ]
        )  # fmt: skip
        == 0
    )
    off = json.loads(out.read_text())["ranks"]["0"]
    assert off["local_argmax"] is False
    assert off["tokens"] == d["ranks"]["0"]["tokens"]


def test_the_warm_up_stops_when_the_sampler_reads_steady(tmp_path, monkeypatch):
    smi = tmp_path / "gpu.csv"
    now = datetime.datetime.now()
    smi.write_text(
        "".join(
            f"{stamp(now - datetime.timedelta(seconds=k))}, {g}, 1200, 5000, 60, 80, 0x0, P0\n"
            for k in range(90, -1, -1)
            for g in (0, 1)
        )
    )
    d = _run(tmp_path, monkeypatch, smi=smi, blocks=1, warm_max="600")
    w = d["ranks"]["0"]["warm"]
    assert w["steady"] is True and w["passes"] == 1 and len(w["checks"]) == 1
    assert w["checks"][0]["ok"] and w["checks"][0]["gpus"]["1"]["n"] >= 45


def test_the_switch_off_refuses_to_run(tmp_path, monkeypatch):
    monkeypatch.setenv("NANOSERVE_TP_LOCAL_ARGMAX", "0")
    argv = [
        "--tiny", "--device", "cpu", "--batch", "4", "--max-tokens", "12",
        "--window-start", "3", "--window-steps", "4", "--blocks", "1",
        "--warm-min-s", "0", "--warm-max-s", "0", "--timeout", "300",
        "--out", str(tmp_path / "x.json"),
    ]  # fmt: skip
    assert alt.main(argv) == 1
    assert not (tmp_path / "x.json").exists()


def test_each_step_takes_the_recording_of_its_arm():
    """With both recordings (a stub graph on CPU), step(ids=False) replays
    the full-gather one and step(ids=True) the ids one, whatever the rows
    allow: the arm, not the rows, picks it."""
    from torch import nn

    from server import tp_argmax as ta
    from server.kernels import paged_attention_triton as pat
    from server.paged_exec import PagedBatchState
    from server.request import Request, SamplingParams
    from server.tensor_parallel import VocabParallelHead
    from tests.test_tp_argmax import StubGraphs, tiny_runner

    runner = tiny_runner()
    pat.use_triton_attention(runner.model)
    st = PagedBatchState(runner, num_blocks=64, block_size=4, fused=True)
    st.add(
        [
            Request(i, "hello there", SamplingParams(max_tokens=10, temperature=0.0))
            for i in range(3)
        ]
    )
    V = runner.model.lm_head.out_features
    lin = nn.Linear(runner.model.lm_head.in_features, V, bias=False)
    runner.model.lm_head = ta.LocalArgmaxHead(VocabParallelHead(lin, 0, 1, None), 0)
    st.local_argmax = True
    st._graphed = StubGraphs(V)
    arms = [False, True, True, False, True, False]
    toks = [st.step(ids=x) or list(st.last_tok) for x in arms]
    assert st._graphed.alts == arms
    assert st.ids_steps == st.alt_steps == 3 and st.graph_steps == 6
    # the ids recording returns 7, the full one's logits peak at 9
    assert [t[0] for t in toks] == [7 if x else 9 for x in arms]
    assert runner.model.lm_head.ids is False


# --- a synthetic session ---------------------------------------------------------

PIN = "1" * 40
TOUCH = {"A": (0.90, 0.16, 0.074), "B": (0.02, 0.10, 0.058)}


def session(
    saved=0.95, drift=0.0, noise=None, clock=None, base=50.0, order=None, wall_b=0.0
):
    """(setup, tests_ok, alt, result, gpu_rows): a session that holds, with
    busy = base + drift * pass - (saved if B), each pass's kinds splitting
    it into the touched kernels (TOUCH) and the rest, wall busy + 1; noise
    (pass, rank) -> ms added to busy; clock arm -> SM MHz."""
    noise = noise or (lambda i, rk: 0.0)
    clock = clock or (lambda arm, g: 1100.0)
    arms = ["A", "B"] + list(order or s.ORDER)
    plan, passes = [], {"0": [], "1": []}
    t0 = datetime.datetime(2026, 12, 24, 1, 0, 0)
    rows = []
    for i, arm in enumerate(arms):
        b = arm == "B"
        st0, st1 = (t0 + datetime.timedelta(seconds=20 * i + k) for k in (0, 15))
        plan.append(
            {
                "pass": i,
                "phase": "warm" if i < 2 else "measure",
                "arm": arm,
                "t0": 0,
                "t1": 0,
                "smi_start": stamp(st0),
                "smi_end": stamp(st1),
                "graph_steps": s.DECODE_STEPS,
                "ids_steps": s.DECODE_STEPS if b else 0,
                "alt_steps": s.DECODE_STEPS if b else 0,
                "tokens_equal_first": True,
                "tokens_sha": "ab" * 8,
            }
        )
        for k in range(16):
            for g in (0, 1):
                ts = stamp(st0 + datetime.timedelta(seconds=k, milliseconds=100))
                rows.append(
                    {
                        "t": ts,
                        "gpu": g,
                        "sm_mhz": clock(arm, g),
                        "mem_mhz": 5000.0,
                        "power_w": 65.0,
                        "temp_c": 80.0,
                        "mask": 0x4,
                        "pstate": "P0",
                    }
                )
        for rk in ("0", "1"):
            busy = base + drift * i - (saved if b else 0.0) + noise(i, rk)
            g, o, sm = TOUCH[arm]
            rest = busy - (g + o + sm)
            passes[rk].append(
                {
                    "pass": i,
                    "steps": s.DECODE_STEPS,
                    "ids_steps": s.DECODE_STEPS if b else 0,
                    "arms": [b],
                    "clean_wall_ms": [busy + 1.0 + (wall_b if b else 0.0)]
                    * s.CLEAN_STEPS,
                    "window": {
                        "steps": s.WINDOW_STEPS,
                        "busy_ms": [busy] * s.WINDOW_STEPS,
                        "wall_ms": [busy + 2.0] * s.WINDOW_STEPS,
                        "kind_ms": {
                            "allgather": g,
                            "other": o,
                            "sampling": sm,
                            "gemm": rest - 9.0,
                            "allreduce": 6.0,
                            "attention": 3.0,
                        },
                        "top": [],
                    },
                }
            )
    head = ["LocalArgmaxHead", s.HEAD_SHAPE]
    alt_json = {
        "exitcodes": [0, 0],
        "ranks": {
            "0": {
                "rank": 0,
                "lm_head": head,
                "local_argmax": True,
                "plan": plan,
                "warm": {"steady": True, "seconds": 300.0, "passes": 2, "checks": [{"ok": True}]},
                "passes": passes["0"],
            },
            "1": {"rank": 1, "lm_head": head, "mismatches": 0, "passes": passes["1"]},
        },
    }  # fmt: skip
    setup = {
        "sha": PIN,
        "sha_pinned": PIN,
        "dirty": "",
        "rc_uv": 0,
        "rc_clone": 0,
        "rc_checkout": 0,
        "rc_sync": 0,
        "rc_model": 0,
        "vocab_head_on": "True",
        "local_argmax_on": "False",
    }
    return setup, True, alt_json, {"rc": 0}, rows


def test_a_session_that_holds():
    res = s.score(*session())
    assert res["called"] and res["verdict"] == "saves GPU time"
    assert res["switch"] == "a default-on change may be proposed"
    assert all(res["items"].values()) and res["items_hit"] == 7
    assert res["busy_saved_ms"] == pytest.approx(0.95)
    assert res["wall_saved_ms"] == pytest.approx(0.95)
    assert res["touched_saved_ms"] == pytest.approx(0.956)
    assert res["untouched_drift_ms"] == pytest.approx(-0.006)
    assert res["pairs_positive"] == {"0": 12, "1": 12}
    assert res["gather_ms"] == {"A": pytest.approx(0.90), "B": pytest.approx(0.02)}
    assert len(res["series"]) == 25 and [x["arm"] for x in res["series"]] == s.ORDER


def test_a_linear_drift_cancels():
    # 0.1 ms a pass is 2.4 ms over the measured passes, all of it cancelled
    res = s.score(*session(drift=0.1))
    assert res["busy_saved_ms"] == pytest.approx(0.95)
    assert res["untouched_drift_ms"] == pytest.approx(-0.006)
    # ABBA's failure in the last session: a step change after the first pass
    # moves one pair only
    jump = s.score(*session(noise=lambda i, rk: 1.4 if i > 2 else 0.0))
    assert jump["pairs_ms"]["busy"]["mean"][0] == pytest.approx(0.95 - 0.7)
    assert all(d == pytest.approx(0.95) for d in jump["pairs_ms"]["busy"]["mean"][1:])


def test_pairs_go_by_neighbours_of_each_b_pass():
    measured = [
        {"arm": a, "ranks": {"0": {"busy": v}, "1": {"busy": v + 1}}}
        for a, v in zip("ABABA", [10.0, 8.0, 12.0, 13.0, 14.0], strict=True)
    ]
    p = s.pairs(measured, "busy")
    assert p["0"] == [11.0 - 8.0, 13.0 - 13.0] and p["1"] == p["0"]
    assert p["mean"] == [3.0, 0.0]


def test_too_few_positive_pairs_is_no_saving():
    # three B passes on rank 1 at their neighbours' level: 9 of 12 positive
    bad = {3, 7, 11}
    res = s.score(*session(noise=lambda i, rk: 0.95 if rk == "1" and i in bad else 0.0))
    assert res["pairs_positive"] == {"0": 12, "1": 9}
    assert not res["items"]["4_pairs_positive_each_rank"]
    assert res["verdict"] == "no measurable saving" and res["switch"] == "stays off"
    # two of them: 10 of 12 still holds
    res = s.score(
        *session(noise=lambda i, rk: 0.95 if rk == "1" and i in {3, 7} else 0.0)
    )
    assert res["items"]["4_pairs_positive_each_rank"]
    # a pair at exactly zero is not positive
    res = s.score(*session(noise=lambda i, rk: 0.95 if i in bad else 0.0))
    assert res["pairs_positive"] == {"0": 9, "1": 9}


def test_the_verdict_floor_and_the_bands():
    res = s.score(*session(saved=0.45))
    assert res["verdict"] == "no measurable saving"
    assert not res["items"]["3_busy_saved_in_band"]
    res = s.score(*session(saved=0.55))
    assert res["verdict"] == "saves GPU time" and res["switch"] == "stays off"
    res = s.score(*session(saved=1.9))
    assert res["verdict"] == "saves GPU time" and res["switch"] == "stays off"
    assert (
        res["items"]["6_wall_saved_in_band"]
        and not res["items"]["3_busy_saved_in_band"]
    )
    for v, ok in ((0.6, True), (1.8, True), (0.599, False), (1.801, False)):
        assert s.score(*session(saved=v))["items"]["3_busy_saved_in_band"] is ok


def test_an_untouched_kernel_shift_fails_the_drift_item():
    # B passes' untouched kernels 0.3 ms slower, as heat did last session
    res = s.score(*session(saved=0.65))
    assert res["untouched_drift_ms"] == pytest.approx(0.65 - 0.956)
    assert not res["items"]["5_untouched_drift_small"]
    res = s.score(*session(saved=0.75))
    assert res["untouched_drift_ms"] == pytest.approx(0.75 - 0.956)
    assert res["items"]["5_untouched_drift_small"]


def test_the_gather_item():
    setup, t, a, r, rows = session()
    for p in a["ranks"]["0"]["passes"] + a["ranks"]["1"]["passes"]:
        k = p["window"]["kind_ms"]
        if p["arms"] == [True]:
            k["allgather"] = 0.11
    assert not s.score(setup, t, a, r, rows)["items"]["2_gather_kernel_time"]
    setup, t, a, r, rows = session()
    for p in a["ranks"]["0"]["passes"] + a["ranks"]["1"]["passes"]:
        if p["arms"] == [False]:
            p["window"]["kind_ms"]["allgather"] = 1.85
    assert not s.score(setup, t, a, r, rows)["items"]["2_gather_kernel_time"]


def test_the_clock_item():
    res = s.score(*session(clock=lambda arm, g: 1100.0 if arm == "A" else 1060.0))
    assert res["clocks"]["0"]["b_over_a_minus_1"] == pytest.approx(1060 / 1100 - 1)
    assert not res["items"]["7_clocks_within_3pct"]
    res = s.score(*session(clock=lambda arm, g: 1100.0 if arm == "A" else 1080.0))
    assert res["items"]["7_clocks_within_3pct"]
    # both GPUs must hold: GPU 1 off by 4%, GPU 0 exact
    one = s.score(
        *session(clock=lambda arm, g: 1056.0 if arm == "B" and g == 1 else 1100.0)
    )
    assert one["clocks"]["0"]["b_over_a_minus_1"] == 0.0
    assert one["clocks"]["1"]["b_over_a_minus_1"] == pytest.approx(-0.04)
    assert not one["items"]["7_clocks_within_3pct"]
    one = s.score(
        *session(clock=lambda arm, g: 1144.0 if arm == "B" and g == 0 else 1100.0)
    )
    assert not one["items"]["7_clocks_within_3pct"]
    assert (
        res["clocks"]["1"]["A"]["passes"] == 13
        and res["clocks"]["1"]["B"]["passes"] == 12
    )
    setup, t, a, r, _ = session()
    assert not s.score(setup, t, a, r, [])["items"]["7_clocks_within_3pct"]


def _breaks():
    """(label, mutation) pairs; each must leave the run unchecked."""

    def r0(x):
        return x[2]["ranks"]["0"]

    def r1(x):
        return x[2]["ranks"]["1"]

    def meas(x):
        return [p for p in r0(x)["plan"] if p["phase"] == "measure"]

    return [
        ("rc", lambda x: x[3].update(rc=124)),
        ("exitcodes", lambda x: x[2].update(exitcodes=[0, 1])),
        ("mismatches", lambda x: r1(x).update(mismatches=1)),
        ("head0", lambda x: r0(x).update(lm_head=["VocabParallelHead", s.HEAD_SHAPE])),
        ("head1", lambda x: r1(x).update(lm_head=["LocalArgmaxHead", [151936, 3584]])),
        ("no local argmax", lambda x: r0(x).update(local_argmax=False)),
        ("tokens warm", lambda x: r0(x)["plan"][0].update(tokens_equal_first=False)),
        ("tokens measured", lambda x: meas(x)[5].update(tokens_equal_first=False)),
        ("hash", lambda x: meas(x)[7].update(tokens_sha="cd" * 8)),
        ("no hash", lambda x: [p.pop("tokens_sha") for p in r0(x)["plan"]]),
        ("order", lambda x: meas(x)[1].update(arm="A")),
        ("one fewer", lambda x: r0(x)["plan"].pop()),
        ("graph steps", lambda x: meas(x)[2].update(graph_steps=126)),
        ("ids steps", lambda x: meas(x)[1].update(ids_steps=0)),
        ("alt steps", lambda x: meas(x)[3].update(alt_steps=0)),
        ("A ids", lambda x: meas(x)[0].update(ids_steps=127)),
        ("rank arm", lambda x: r1(x)["passes"][3].update(arms=[False])),
        ("rank mixed", lambda x: r1(x)["passes"][4].update(arms=[False, True])),
        ("rank ids", lambda x: r0(x)["passes"][5].update(ids_steps=100)),
        ("rank steps", lambda x: r1(x)["passes"][6].update(steps=126)),
        ("window", lambda x: r0(x)["passes"][7]["window"].update(steps=19)),
        ("clean", lambda x: r1(x)["passes"][8]["clean_wall_ms"].pop()),
        ("no window", lambda x: r0(x)["passes"][9].update(window=None)),
        ("passes", lambda x: r1(x)["passes"].pop()),
        ("no alt", lambda x: x.__setitem__(2, None)),
    ]


@pytest.mark.parametrize("label,mut", _breaks(), ids=[b[0] for b in _breaks()])
def test_every_break_leaves_the_session_uncalled(label, mut):
    x = list(session())
    mut(x)
    res = s.score(*x)
    assert res["run_ok"] is False and res["called"] is False, label
    assert res["verdict"] == "not called" and res["switch"] == "stays off"


def test_setup_tests_and_steadiness_gate_the_call():
    for k, v in (
        ("sha", "2" * 40),
        ("dirty", " M x"),
        ("rc_model", 1),
        ("vocab_head_on", "False"),
        ("local_argmax_on", "True"),
    ):
        x = list(session())
        x[0] = {**x[0], k: v}
        res = s.score(*x)
        assert not res["setup_ok"] and not res["called"], k
        assert res["verdict"] == "not called" and res["switch"] == "stays off"
    for bad in (False, None):
        x = list(session())
        x[1] = bad
        assert s.score(*x)["verdict"] == "not called"
    x = list(session())
    x[2]["ranks"]["0"]["warm"]["steady"] = False
    res = s.score(*x)
    assert res["run_ok"] and not res["steady"] and res["verdict"] == "not called"
    # the measurements are still scored, for the record
    assert res["items"]["3_busy_saved_in_band"] and not res["items"]["1_called"]


def test_load_dir_and_main(tmp_path, capsys):
    setup, _, a, r, rows = session()
    (tmp_path / "setup.result.json").write_text(json.dumps(setup))
    (tmp_path / "tests.result.json").write_text(json.dumps({"ok": True}))
    (tmp_path / "alt.json").write_text(json.dumps(a))
    (tmp_path / "alt.result.json").write_text(json.dumps(r))
    (tmp_path / "gpu.csv").write_text(
        "".join(
            f"{x['t']}, {x['gpu']}, {x['sm_mhz']}, 5000, 65.0, 80, 0x0000000000000004, P0\n"
            for x in rows
        )
    )
    out = tmp_path / "summary.json"
    assert s.main([str(tmp_path), "--out", str(out)]) == 0
    got = json.loads(out.read_text())
    assert got["verdict"] == "saves GPU time" and got["items_hit"] == 7
    assert "verdict: saves GPU time" in capsys.readouterr().out
    (tmp_path / "alt.json").write_text('{"ranks": ')
    assert s.score(*s.load_dir(str(tmp_path)))["verdict"] == "not called"


# --- the kernel script -----------------------------------------------------------


def test_the_script_runs_tests_then_the_sampler_then_the_part():
    src = SCRIPT.read_text()
    main = src[src.index("def main()") :]
    i, j, k = (
        main.index(x)
        for x in ('sh(TESTS, cap("tests")', "SMI_CMD", "alt_part(model_path)")
    )
    assert i < j < k
    m = _script()
    assert m.SHA == "__SHA__" and m.CAPS_S == {"tests": 480, "alt": 2100}
    assert m.SESSION_S == 2700 and m.HARD_S == 2760 and m.SETUP_S == 900
    assert m.ENV["NANOSERVE_TP_LOCAL_ARGMAX"] == "0"
    assert "tests/test_tp_argmax_alt_t4.py" in m.TESTS
    assert "vllm" not in src.lower().replace("vllm is not installed", "")


def test_the_part_runs_the_module_with_the_switch_on_and_the_sampler(monkeypatch):
    m = _script()
    seen = []

    def sh(cmd, cap_s=None, cwd=None, env=None, log=None):
        seen.append((cmd, dict(env or {}), cap_s))
        return 0

    monkeypatch.setattr(m, "sh", sh)
    monkeypatch.setattr(m, "clear_gpus", lambda: "")
    monkeypatch.setattr(m, "load", lambda p: {})
    got = {}
    monkeypatch.setattr(m, "emit", lambda name, obj: got.update({name: obj}))
    m.alt_part("/m")
    ((cmd, env, cap_s),) = seen
    assert cmd.startswith(".venv/bin/python -m bench.tp_argmax_alt --model /m ")
    assert (
        f"--smi-csv {m.OUT}/gpu.csv --partial-dir {m.OUT} --out {m.OUT}/alt.json" in cmd
    )
    assert env["NANOSERVE_TP_LOCAL_ARGMAX"] == "1"
    assert env["NANOSERVE_GRAPH_PREFILL"] == "1" and env["NANOSERVE_FUSED_ATTN"] == "3"
    assert 1 <= cap_s <= 2100
    assert got["alt"]["rc"] == 0 and got["alt"]["tokens_equal"] is False
    assert got["alt"]["partial_lines"] == [0, 0]


def test_the_parts_fit_the_session():
    m = _script()
    a = alt.parse_args(["--out", "x"])
    # the warm-up's ceiling and the measured passes fit the part's cap with
    # room for the load and a pass of up to 30 s each
    assert a.warm_max_s + 30 + 25 * 30 + 180 <= m.CAPS_S["alt"]
    # the backstop plus 120 s for Kaggle's own start and stop, as last session
    assert m.HARD_S + 120 == 0.8 * 3600


def test_the_scorer_uses_the_modules_helpers():
    # the kinds the scorer reads are the step profiler's
    from bench import tp_stepprof

    names = {k for k, _ in tp_stepprof.KINDS} | {"other"}
    assert set(s.TOUCHED) <= names
    assert copy.deepcopy(s.ORDER) == alt.order(s.BLOCKS)


def test_a_consistent_run_in_another_order_is_refused():
    """Counters, arms and windows all agree, but the passes ran A B B A ...:
    only the order check catches it."""
    abba = list("ABBA" * 6 + "A")
    assert abba.count("B") == 12 and len(abba) == 25
    res = s.score(*session(order=abba))
    assert not res["run_ok"] and res["verdict"] == "not called"
    assert any("measured arms" in w for w in res["run_why"])


def test_the_wall_items_band():
    # B's clean steps 0.75 ms slower than its busy time says: 0.2 ms saved
    res = s.score(*session(wall_b=0.75))
    assert res["wall_saved_ms"] == pytest.approx(0.2)
    assert not res["items"]["6_wall_saved_in_band"]
    assert res["verdict"] == "saves GPU time"  # the verdict is GPU time only
    res = s.score(*session(wall_b=-1.1))
    assert res["wall_saved_ms"] == pytest.approx(2.05)
    assert not res["items"]["6_wall_saved_in_band"]
    for wb, ok in ((0.6, True), (-1.0, True), (0.7, False), (-1.1, False)):
        assert s.score(*session(wall_b=wb))["items"]["6_wall_saved_in_band"] is ok


# --- the prediction --------------------------------------------------------------

FIRST = ROOT / "results" / "tp_local_argmax_t4"


def _doc():
    return " ".join(DOC_PATH.read_text().split())


def test_the_table_is_the_scorers():
    t = {}
    for line in DOC_PATH.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 4 and cells[0].isdigit():
            t[int(cells[0])] = cells
    assert sorted(t) == list(range(1, 8))
    ga, gb = s.GATHER_A_BAND_MS, s.GATHER_B_MAX_MS
    assert t[2][2] == f"A {ga[0]} to {ga[1]} ms; B at most {gb:.2f} ms"
    assert t[3][2] == f"{s.BUSY_SAVED_BAND_MS[0]} to {s.BUSY_SAVED_BAND_MS[1]} ms"
    assert t[3][3] == "0.95 ms"
    assert t[4][2] == f"at least {s.PAIRS_POS_MIN} of {s.BLOCKS} on each rank"
    assert t[5][2] == f"within ±{s.DRIFT_MAX_MS} ms"
    assert t[6][2] == f"{s.WALL_SAVED_BAND_MS[0]} to {s.WALL_SAVED_BAND_MS[1]} ms"
    assert t[7][2] == f"within {s.CLOCK_REL_MAX:.0%}"
    d = _doc()
    assert f"the busy time saved is at least {s.SAVES_MIN_MS} ms and item 4 holds" in d
    assert (
        "the mean of the 12 pairs" in t[3][1] and "the mean of the 12 pairs" in t[6][1]
    )


def test_the_design_is_the_modules_defaults():
    a, d = alt.parse_args(["--out", "x"]), _doc()
    assert (
        f"decode steps {a.window_start} to {a.window_start + a.window_steps - 1}" in d
    )
    c = alt.PassClock(a, False, lambda: None).clean(a.max_tokens - 1)
    assert f"the {len(c)} clean steps, {c[0]} to 34 and 65 to {c[-1]}" in d
    assert c[29] == 34 and c[30] == 65 and a.clean_gap == 5
    assert f"From {a.warm_min_s:.0f} s on" in d
    assert (
        f"over the last {a.steady_window_s:.0f} s, each GPU has at least {a.steady_min_samples} samples"
        in d
    )  # noqa: E501
    assert f"is at most {a.steady_range_c:.0f} °C" in d
    assert f"within ±{a.steady_range_c / 2:.0f} °C of the window's midpoint" in d
    assert f"or at {a.warm_max_s:.0f} s" in d
    n = len(alt.order(a.blocks))
    assert f"{n} passes, A B A B ... A" in d and f"each of the {a.blocks} B passes" in d
    assert (
        f"{a.batch} short prompts" in d
        and f"{a.max_tokens} greedy tokens each: {a.max_tokens - 1} decode steps" in d
    )  # noqa: E501
    assert f"of shape [{s.HEAD_SHAPE[0]}, {s.HEAD_SHAPE[1]}]" in d


def test_the_budget_is_the_scripts():
    m, d = _script(), _doc()
    assert f"`SESSION_S` is {m.SESSION_S:,} s" in d
    assert f"(`HARD_S` {m.HARD_S:,} s)" in d
    assert (
        f"that makes {m.HARD_S + 120:,} s, which is {(m.HARD_S + 120) / 3600:.1f} h"
        in d
    )
    assert (
        f"setup at {m.SETUP_S} s, the tests at {m.CAPS_S['tests']} s and the alt "
        f"part at {m.CAPS_S['alt']:,} s"
    ) in d
    a = alt.parse_args(["--out", "x"])
    first = json.loads((FIRST / "session" / "setup.result.json").read_text())
    tests = json.loads((FIRST / "session" / "tests.result.json").read_text())
    old = json.loads((ROOT / "results/tp7b_gap/session/setup.result.json").read_text())
    setup_s, tests_s = round(first["minutes"] * 60), round(tests["part_minutes"] * 60)
    n = len(alt.order(a.blocks))
    lo = setup_s + tests_s + 120 + a.warm_min_s + n * 10
    hi = setup_s + tests_s + 120 + 2 * a.warm_min_s + n * 15
    assert (
        f"Expected, about {lo / 3600:.2f} to {hi / 3600:.2f} h ({lo:,.0f} to {hi:,.0f} s)"
    ) in d
    assert (
        f"setup {setup_s} s, as in the first session ({first['minutes']} min, an {first['model_dl_s']} s download)"
        in d
    )  # noqa: E501
    assert (
        f"the tests {tests_s} s, as in the first session ({tests['part_minutes']} min)"
        in d
    )
    big = setup_s - first["model_dl_s"] + old["model_dl_s"]
    pess = big + 2 * 180 + 120 + a.warm_max_s + n * 30
    assert f"Pessimistic, about {pess / 3600:.2f} h ({pess:,.0f} s)" in d
    assert (
        f"setup {big} s: the first session's, with the {old['model_dl_s']} s download"
        in d
    )
    assert (
        pess + 60 + 120 < 0.8 * 3600
        and pess - big <= m.CAPS_S["tests"] + m.CAPS_S["alt"]
    )


def test_the_first_sessions_figures():
    d = _doc()
    sm = json.loads((FIRST / "summary.json").read_text())
    assert "0.27 ms of GPU time saved" in d and round(sm["busy_saved_ms"], 2) == 0.27
    assert f"cut TPOT by {sm['tpot_saved_ms']:.2f} ms in both orders" in d
    assert f"per-step {sm['wall_saved_ms']:.2f} ms" in d
    g = sm["allgather_ms"]
    assert "took 0.90 ms on the first session's host" in d
    assert round((g["step_off_1"] + g["step_off_2"]) / 2, 2) == 0.90
    assert (
        f"took {g['step_on_1']:.3f} and {g['step_on_2']:.3f} ms in the first session"
        in d
    )
    k = {
        x: json.loads((FIRST / "session" / f"{x}.json").read_text())["summary"]
        for x in ("step_off_1", "step_off_2", "step_on_1", "step_on_2")
    }

    def arm(runs, kind):
        return statistics.fmean(
            k[r][rk]["window_kind_ms"].get(kind, 0.0) for r in runs for rk in ("0", "1")
        )

    off, on = ("step_off_1", "step_off_2"), ("step_on_1", "step_on_2")
    saved = {x: arm(off, x) - arm(on, x) for x in ("allgather", "other", "sampling")}
    assert (
        f"cost {sum(saved.values()):.2f} ms a step less in the first session: the gather "
        f'{saved["allgather"]:.2f} ms, the "other" kernels around it '
        f"{saved['other']:.2f} ms and the argmax {saved['sampling']:.3f} ms"
    ) in d
    pr109 = json.loads((ROOT / "results/tp7b_gap/session/step_on.json").read_text())
    assert (
        f"{pr109['summary']['0']['window_kind_ms']['allgather']:.2f} ms on PR 109's"
        in d
    )
    rest = {
        r: statistics.fmean(
            sum(
                v for kk, v in k[r][rk]["window_kind_ms"].items() if kk not in s.TOUCHED
            )
            for rk in ("0", "1")
        )
        for r in k
    }
    assert (
        f"moved {abs(rest['step_off_2'] - rest['step_on_2']):.2f} ms between its last two"
        in d
    )
    drift = statistics.fmean(rest[r] for r in on) - statistics.fmean(
        rest[r] for r in off
    )
    assert f"The first session's {drift:.2f} ms is what the item would catch" in d
    setup = json.loads((FIRST / "session" / "setup.result.json").read_text())
    tests = json.loads((FIRST / "session" / "tests.result.json").read_text())
    # the first session's setup and tests run back to back
    assert tests["minutes"] == pytest.approx(setup["minutes"] + tests["part_minutes"])


def test_the_pushed_prediction_is_a_byte_prefix():
    import hashlib

    raw = DOC_PATH.read_bytes()
    assert hashlib.sha256(raw[:10704]).hexdigest() == (
        "5f64f9835ae557dedd9d2a25e36457a6def23835a0abd467e2281644b74aeecc"
    )
    add = raw[10704:].decode()
    assert add.startswith(
        "\n## Addendum (2026-12-24, before the session, after Verifier 2's review of"
        " PR 113)"
    )
    flat = " ".join(add.split())
    assert (
        "The first (switch-off) run ran cooler and faster than the three after it."
        in flat
    )
    assert (
        "Nothing in the design, the prediction, the bands or the verdicts changes."
        in flat
    )


def test_the_second_addendum():
    raw = DOC_PATH.read_text()
    i = raw.index(
        "## Addendum (2026-12-24, before the session, after Verifier 2's review of PR 114)"
    )  # noqa: E501
    add = " ".join(raw[i:].split())
    assert i > raw.index(
        "## Addendum (2026-12-24, before the session, after Verifier 2's review of PR 113)"
    )  # noqa: E501
    a, m = alt.parse_args(["--out", "x"]), _script()
    assert f"must also be at least {a.steady_min_power_w:.0f} W" in add
    assert f"over the {a.steady_window_s:.0f} s window" in add
    assert f"falls on step {a.window_start - 1}" in add
    assert (
        f"the window ({a.window_start} to {a.window_start + a.window_steps - 1})" in add
    )
    assert "`alt.rank<r>.partial.jsonl`" in add and "`read_partial` rebuilds it" in add
    assert "Nothing in the prediction, the bands or the verdicts changes." in add
    # the timings, from session 1's step runs
    passes, outside = [], []
    for k in ("step_off_1", "step_on_1", "step_on_2", "step_off_2"):
        d = json.loads((FIRST / "session" / f"{k}.json").read_text())
        r = json.loads((FIRST / "session" / f"{k}.result.json").read_text())
        dd = d["ranks"]["0"]["decode_t0_t1"]
        passes.append(dd["2"][1] - dd["2"][0])  # the profiled pass
        outside.append(r["part_minutes"] * 60 - (dd["2"][1] - dd["0"][0]))
    assert f"each profiled pass took {min(passes):.1f} to {max(passes):.1f} s" in add
    lo_l, hi_l = round(min(outside)), round(max(outside))
    assert f"spent {lo_l} to {hi_l} s outside its passes" in add
    first = json.loads((FIRST / "session" / "setup.result.json").read_text())
    tests = json.loads((FIRST / "session" / "tests.result.json").read_text())
    old = json.loads((ROOT / "results/tp7b_gap/session/setup.result.json").read_text())
    setup_s, tests_s = round(first["minutes"] * 60), round(tests["part_minutes"] * 60)
    n = len(alt.order(a.blocks))
    lo = setup_s + tests_s + lo_l + a.warm_min_s + n * 7
    hi = setup_s + tests_s + hi_l + 2 * a.warm_min_s + n * 10
    assert (
        f"about {lo / 3600:.2f} to {hi / 3600:.2f} h ({lo:,.0f} to {hi:,.0f} s)" in add
    )
    big = setup_s - first["model_dl_s"] + old["model_dl_s"]
    pess = big + 2 * 180 + hi_l + a.warm_max_s + n * 30
    assert f"**Pessimistic:** about {pess / 3600:.2f} h ({pess:,.0f} s)" in add
    part = hi_l + a.warm_max_s + n * 30
    assert f"make {part:,.0f} s, inside its {m.CAPS_S['alt']:,} s cap" in add
    assert part <= m.CAPS_S["alt"] and pess + 180 <= 0.8 * 3600


def test_the_replay_on_session_1():
    """The two rules, replayed on session 1's sampler from 240 s on."""
    add = " ".join(DOC_PATH.read_text().split())
    rows = alt.read_smi(str(FIRST / "session" / "gpu.csv"))
    t0 = alt.smi_stamp(rows[0][0])
    stamps = sorted({r[0] for r in rows if r[1] == 0})

    def first(power):
        for st in stamps:
            el = (alt.smi_stamp(st) - t0).total_seconds()
            if el >= 240:
                r = alt.steady(rows, st, 60, 4.0, 45, power)
                if r["ok"]:
                    return round(el), r["gpus"]
        return None

    el, g = first(0.0)
    lo = min(v["min"] for v in g.values())
    hi = max(v["max"] for v in g.values())
    p0, p1 = (g[k]["power_mean"] for k in ("0", "1"))
    assert max(p0, p1) < 40.0
    assert (
        f'first reads "steady" at {el} s, during a reload, at {lo:.0f} to {hi:.0f} °C '
        f"and a mean of {p0:.1f} and {p1:.1f} W"
    ) in add
    el2, g2 = first(40.0)
    lo2 = min(v["min"] for v in g2.values())
    hi2 = max(v["max"] for v in g2.values())
    assert el2 > el and hi2 < 80
    assert f'it first reads "steady" at {el2} s, at {lo2:.0f} to {hi2:.0f} °C' in add


def test_an_idle_sampler_never_reads_steady(tmp_path, monkeypatch):
    """The driver passes the power floor to the rule: a steady temperature
    at idle power stops the warm-up at its ceiling, not steady."""
    smi = tmp_path / "gpu.csv"
    now = datetime.datetime.now()
    smi.write_text(
        "".join(
            f"{stamp(now - datetime.timedelta(seconds=k))}, {g}, 300, 405, 20, 66, 0x1, P0\n"
            for k in range(90, -1, -1)
            for g in (0, 1)
        )
    )
    d = _run(tmp_path, monkeypatch, smi=smi, blocks=1, warm_max="0")
    w = d["ranks"]["0"]["warm"]
    assert w["steady"] is False and w["rule"]["min_power_w"] == 40.0
    (chk,) = w["checks"]
    assert chk["gpus"]["0"]["power_mean"] == 20.0 and chk["gpus"]["0"]["n"] >= 45


def test_each_rank_writes_a_pass_before_the_next_ends(tmp_path, monkeypatch):
    """Between passes, not at exit: a cap or a crash can only keep what was
    written as the run went."""
    d = _run(tmp_path, monkeypatch, blocks=2)
    plan = d["ranks"]["0"]["plan"]
    for rank in (0, 1):
        lines = [
            json.loads(x)
            for x in (tmp_path / "partial" / f"alt.rank{rank}.partial.jsonl")
            .read_text()
            .splitlines()
        ]
        recs = [x for x in lines if "record" in x]
        assert [x["pass"] for x in recs] == list(range(len(plan)))
        for x in recs[:-1]:
            assert x["t"] < plan[x["pass"] + 1]["t1"], (rank, x["pass"])


def test_window_stats_counts_every_kernel():
    kernels = [
        ("gemm_a", 0.0, 10.0),
        ("ncclDevKernel_AllGather_RING_LL(x)", 12.0, 13.0),
        ("gemm_a", 100.0, 108.0),
        ("argmax_k", 109.0, 110.0),
        ("gemm_a", 300.0, 301.0),  # outside both steps
    ]
    w = alt.window_stats([(0.0, 50.0), (100.0, 150.0)], kernels)
    assert w["step_kernels"] == [2, 2]
    # the kernel outside both steps (the profiler's first step) counts nowhere
    assert w["kernel_counts"] == {
        "argmax_k": 1,
        "gemm_a": 2,
        "ncclDevKernel_AllGather_RING_LL(x)": 1,
    }
    assert sum(w["kernel_counts"].values()) == sum(w["step_kernels"])
    assert {t["name"]: t["count"] for t in w["top"]}["gemm_a"] == 2
    assert w["busy_ms"] == [0.011, 0.009] and w["steps"] == 2


def test_flush_gives_the_plan_entry_to_the_newest_pass_only(tmp_path):
    a = alt.parse_args(["--out", "x", "--partial-dir", str(tmp_path)])
    clock = alt.PassClock(a, False, lambda: None, rank=0)
    for _ in range(2):
        clock.passes.append({"steps": [(0.0, 0.001, True)] * 3, "t0": 0.0})
    clock.flush({"pass": 1, "arm": "B"})
    clock.flush({"pass": 9})  # nothing left to write
    part = alt.read_partial(str(tmp_path))
    assert [q["pass"] for q in part["0"]["passes"]] == [0, 1]
    assert part["0"]["plan"] == [{"pass": 1, "arm": "B"}]


def test_read_partial_skips_a_bad_line_anywhere(tmp_path):
    good = {"rank": 1, "pass": 0, "record": {"pass": 0}, "plan": None}
    (tmp_path / "alt.rank1.partial.jsonl").write_text(
        json.dumps(good)
        + "\n{broken\n"
        + json.dumps({**good, "pass": 1, "record": {"pass": 1}})
        + "\n"
    )
    assert [q["pass"] for q in alt.read_partial(str(tmp_path))["1"]["passes"]] == [0, 1]


def test_kernel_names_sharing_the_cut_add_up():
    long = "k" * 160
    kernels = [
        (long + "_a", 0.0, 1.0),
        (long + "_b", 2.0, 3.0),
        (long + "_b", 4.0, 5.0),
    ]
    w = alt.window_stats([(0.0, 10.0)], kernels)
    assert w["kernel_counts"] == {long: 3}


def test_item_7_needs_samples_from_both_gpus():
    """GPU 1's clock samples missing (or none at all): item 7 cannot hold."""
    setup, tests_ok, alt_d, result, rows = session()
    assert s.score(setup, tests_ok, alt_d, result, rows)["items"][
        "7_clocks_within_3pct"
    ]
    only0 = [r for r in rows if r["gpu"] == 0]
    res = s.score(setup, tests_ok, alt_d, result, only0)
    assert (
        list(res["clocks"]) == ["0"] and res["clocks"]["0"]["b_over_a_minus_1"] == 0.0
    )
    assert not res["items"]["7_clocks_within_3pct"]
    only1 = [r for r in rows if r["gpu"] == 1]
    assert not s.score(setup, tests_ok, alt_d, result, only1)["items"][
        "7_clocks_within_3pct"
    ]
    assert not s.score(setup, tests_ok, alt_d, result, [])["items"][
        "7_clocks_within_3pct"
    ]


def test_the_third_addendum():
    raw = DOC_PATH.read_text()
    head = "## Addendum (2026-12-24, before the session, after Verifier 2's review of 434b58e)"
    i = raw.index(head)
    assert i > raw.index("after Verifier 2's review of PR 114)")
    add = " ".join(raw[i:].split())
    a, m = alt.parse_args(["--out", "x"]), _script()
    w0, w1 = a.window_start, a.window_start + a.window_steps - 1
    assert f"cover the window's {a.window_steps} steps only** ({w0} to {w1})" in add
    assert f"The profiler starts at step {w0 - 1}" in add
    # the room left: the session less the pessimistic setup and tests at cap
    first = json.loads((FIRST / "session" / "setup.result.json").read_text())
    old = json.loads((ROOT / "results/tp7b_gap/session/setup.result.json").read_text())
    big = round(first["minutes"] * 60) - first["model_dl_s"] + old["model_dl_s"]
    room = m.SESSION_S - (big + 2 * 180)
    outside = []
    for k in ("step_off_1", "step_on_1", "step_on_2", "step_off_2"):
        d = json.loads((FIRST / "session" / f"{k}.json").read_text())
        r = json.loads((FIRST / "session" / f"{k}.result.json").read_text())
        dd = d["ranks"]["0"]["decode_t0_t1"]
        outside.append(r["part_minutes"] * 60 - (dd["2"][1] - dd["0"][0]))
    part = round(max(outside)) + a.warm_max_s + len(alt.order(a.blocks)) * 30
    assert f"{room:,.0f} s of the session are left for the alt part" in add
    assert f"Its pessimistic {part:,.0f} s leaves {room - part:,.0f} s spare" in add
    assert 0 < room - part and part <= m.CAPS_S["alt"]


def test_the_doc_keeps_434b58e_as_a_prefix():
    """The doc as pushed at 434b58e (with the second addendum) stays a byte
    prefix; later changes append."""
    raw = DOC_PATH.read_bytes()
    assert (
        hashlib.sha256(raw[:13831]).hexdigest()
        == "00bc70b63d58c0b0d3314f03cc1abfa72a39768633c61437a38b12557cdc6f90"
    )
