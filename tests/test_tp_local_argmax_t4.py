"""The local-argmax session on two T4s (docs/tp_local_argmax_t4.md): its
scorer on a synthetic session, the served arm, the step profiler's new
fields on two CPU processes, and the kernel script and the prediction
against the scorer's constants."""

from __future__ import annotations

import copy
import importlib.util
import json
import pathlib
import re

import pytest

from bench import compare
from bench import tp_local_argmax_summary as s
from tests.test_readme_numbers import directed

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = (ROOT / "docs" / "tp_local_argmax_t4.md").read_text()
SCRIPT = ROOT / "scripts" / "kaggle_tp_local_argmax.py"
SHA = "a" * 40


def _script():
    spec = importlib.util.spec_from_file_location("kla", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# --- a synthetic session -------------------------------------------------------

# a served text longer than the gate's 64-character prefix
TEXT = "The answer to prompt {} runs on for more than sixty-four characters of text."
TOKENS = [[(7 * i + j) % 97 for j in range(128)] for i in range(32)]
BUSY = {"step_off_1": 54.4, "step_on_1": 52.9, "step_on_2": 52.7, "step_off_2": 54.0}
WALL = {"step_off_1": 57.0, "step_on_1": 55.9, "step_on_2": 55.7, "step_off_2": 56.6}


def _step(name):
    on = name in s.ON_STEPS
    summ = {
        rk: {
            "window_busy_ms": {"mean": BUSY[name] - 0.3 * int(rk)},
            "clean_step_ms": {"mean": WALL[name] - 0.2 * int(rk)},
            "window_kind_ms": {
                "allgather": 0.03 if on else 1.56,
                "sampling": 0.04 if on else 0.078,
                "gemm": 39.4,
            },
            "window_inside_decode": True,
            "window_steps": 20,
        }
        for rk in ("0", "1")
    }
    head = "LocalArgmaxHead" if on else "VocabParallelHead"
    return {
        "exitcodes": [0, 0],
        "summary": summ,
        "ranks": {
            "0": {
                "lm_head": ["VocabParallelHead", [76032, 3584]],
                "lm_head_after": head,
                "local_argmax": on,
                "ids_steps": 381 if on else 0,
                "alt_steps": 381 if on else 0,
                "graph_steps": 381,
                "passes_equal": True,
                "tokens": copy.deepcopy(TOKENS),
            },
            "1": {
                "lm_head": ["VocabParallelHead", [76032, 3584]],
                "lm_head_after": head,
                "mismatches": 0,
            },
        },
    }


def _cell(which, tpot, toks):
    name = "nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2"
    if which == s.ON:
        name += "+local_argmax"
    return {
        "server": name,
        "ready_s": 150.0,
        "runs": [
            {
                "tokens_per_s": toks + d,
                "tpot_p50_ms": tpot - d / 10,
                "errors": 0,
                "completion_tokens": 64 * 128,
                "samples": [
                    {"prompt_id": i, "text": TEXT.format(i)} for i in range(32)
                ],
                "gpu_during": {"sm_mhz_mean": 1150.0},
            }
            for d in (-1.0, 0.0, 1.0)
        ],
    }


def _round(order):
    cells = {s.OFF: _cell(s.OFF, 57.5, 540.0), s.ON: _cell(s.ON, 56.0, 554.0)}
    first = [s.OFF, s.ON] if order == "off_first" else [s.ON, s.OFF]
    return {"complete": True, "cells": [cells[k] for k in first]}


def _log(which):
    lines = [
        f"nanoserve tp rank {r}/2: lm_head VocabParallelHead [76032, 3584]"
        for r in (0, 1)
    ]
    if which == s.ON:
        lines += [
            f"nanoserve tp rank {r}/2: lm_head LocalArgmaxHead [76032, 3584]"
            for r in (0, 1)
        ]
    return "\n".join(["INFO starting"] + lines + ["INFO ready"]) + "\n"


def session():
    steps = {k: _step(k) for k in s.STEPS}
    rounds = {k: _round(v) for k, v in s.ROUNDS.items()}
    logs = {k: {s.OFF_LOG: _log(s.OFF), s.ON_LOG: _log(s.ON)} for k in s.ROUNDS}
    setup = {
        "sha": SHA,
        "sha_pinned": SHA,
        "dirty": "",
        "rc_uv": 0,
        "rc_clone": 0,
        "rc_checkout": 0,
        "rc_sync": 0,
        "rc_model": 0,
        "vocab_head_on": "True",
        "local_argmax_on": "False",
    }
    return steps, rounds, logs, setup, True


def test_the_synthetic_session_is_called_and_saves():
    res = s.score(*session())
    assert res["called"] and res["verdict"] == "saves GPU time"
    assert res["served_verdict"] == "faster served"
    assert res["busy_saved_ms"] == pytest.approx(1.4)
    assert res["wall_saved_ms"] == pytest.approx(1.0)
    assert res["tpot_saved_ms"] == pytest.approx(1.5)
    assert res["tok_s_ratio"] == pytest.approx(554 / 540)
    assert res["items_hit"] == 7 and all(res["items"].values())
    assert set(res["busy_pairs_ms"]) == {"step_off_1-step_on_1", "step_off_2-step_on_2"}


def _break(path):
    def f(sess):
        steps, rounds, logs, setup, tests = sess
        top = {"steps": steps, "rounds": rounds, "logs": logs, "setup": setup}
        *keys, last = path[0]
        d = top
        for k in keys:
            d = d[k]
        d[last] = path[1]
        return steps, rounds, logs, setup, tests

    return f


STEP_BREAKS = [
    (("steps", "step_on_2", "ranks", "0", "tokens", 5), [0] * 128),
    (("steps", "step_on_1", "ranks", "0", "alt_steps"), 380),
    (("steps", "step_on_1", "ranks", "0", "ids_steps"), 380),
    (("steps", "step_off_2", "ranks", "0", "ids_steps"), 1),
    (("steps", "step_off_1", "ranks", "0", "alt_steps"), 1),
    (("steps", "step_on_2", "ranks", "1", "lm_head_after"), "VocabParallelHead"),
    (("steps", "step_off_1", "ranks", "0", "lm_head_after"), "LocalArgmaxHead"),
    (("steps", "step_on_1", "ranks", "0", "local_argmax"), False),
    (("steps", "step_off_2", "ranks", "0", "lm_head"), ["Linear", [152064, 3584]]),
    (("steps", "step_off_2", "summary", "1", "window_inside_decode"), False),
    (("steps", "step_on_1", "summary", "0", "window_steps"), 19),
    (("steps", "step_on_1", "exitcodes"), [0, 1]),
    (("steps", "step_off_1", "ranks", "1", "mismatches"), 2),
    (("steps", "step_off_1", "ranks", "0", "passes_equal"), False),
    (("setup", "dirty"), " M server/x.py"),
    (("setup", "sha"), "b" * 40),
    (("setup", "rc_model"), 124),
    (("setup", "local_argmax_on"), "True"),
    (("setup", "vocab_head_on"), "False"),
]


@pytest.mark.parametrize("brk", STEP_BREAKS, ids=lambda b: ".".join(map(str, b[0][1:])))
def test_a_broken_step_run_or_setup_voids_both_verdicts(brk):
    res = s.score(*_break(brk)(session()))
    assert not res["called"]
    assert res["verdict"] == "not called" and res["served_verdict"] == "not called"


def test_failing_tests_void_both_verdicts():
    steps, rounds, logs, setup, _ = session()
    res = s.score(steps, rounds, logs, setup, False)
    assert res["verdict"] == res["served_verdict"] == "not called"


def test_a_missing_step_run_voids_both_verdicts():
    steps, rounds, logs, setup, tests = session()
    steps["step_off_2"] = None
    res = s.score(steps, rounds, logs, setup, tests)
    assert res["verdict"] == "not called"


ROUND_BREAKS = [
    ("on_log_has_no_local_head", lambda r, lg: lg["round_1"].update({s.ON_LOG: _log(s.OFF)})),
    ("off_log_has_the_local_head", lambda r, lg: lg["round_2"].update({s.OFF_LOG: _log(s.ON)})),
    ("a_log_is_missing", lambda r, lg: lg["round_2"].update({s.ON_LOG: None})),
    ("one_rank_only", lambda r, lg: lg["round_1"].update({s.OFF_LOG: _log(s.OFF).replace("rank 1/2", "rank 0/2")})),
    ("errors", lambda r, lg: r["round_1"]["cells"][0]["runs"][1].update({"errors": 1})),
    ("short", lambda r, lg: r["round_2"]["cells"][1]["runs"][0].update({"completion_tokens": 8000})),
    ("incomplete", lambda r, lg: r["round_2"].update({"complete": False})),
    ("two_runs", lambda r, lg: r["round_1"]["cells"][1]["runs"].pop()),
    ("texts_differ", lambda r, lg: [x.update({"text": "other " + x["text"]}) for x in r["round_1"]["cells"][1]["runs"][0]["samples"][:9]]),
    ("an_arm_missing", lambda r, lg: r["round_1"]["cells"].pop()),
]  # fmt: skip


@pytest.mark.parametrize("name,brk", ROUND_BREAKS, ids=[b[0] for b in ROUND_BREAKS])
def test_a_broken_round_voids_the_session_and_the_served_verdict_only(name, brk):
    steps, rounds, logs, setup, tests = session()
    brk(rounds, logs)
    res = s.score(steps, rounds, logs, setup, tests)
    assert not res["called"] and not res["items"]["1_called"]
    assert res["served_verdict"] == "not called"
    assert not res["items"]["6_tpot_saved_in_band_and_both_rounds"]
    assert not res["items"]["7_tok_s_ratio_in_band"]
    # the per-step verdict stands on the step runs
    assert res["verdict"] == "saves GPU time"


def test_the_text_gate_allows_a_few_served_differences():
    steps, rounds, logs, setup, tests = session()
    # 8 texts part after their first 64 characters: 24 identical, all 32
    # share the prefix, so the gate passes
    for x in rounds["round_2"]["cells"][0]["runs"][0]["samples"][:8]:
        x["text"] = x["text"][:70] + " and then differs"
    res = s.score(steps, rounds, logs, setup, tests)
    g = res["rounds"]["round_2"]["gate"]
    assert (g["identical"], g["prefix_equal"], g["ok"]) == (24, 32, True)
    assert res["called"]
    # a ninth, or three that part early, fail it
    for x in rounds["round_2"]["cells"][0]["runs"][0]["samples"][8:9]:
        x["text"] = x["text"][:70] + " and then differs"
    assert not s.score(steps, rounds, logs, setup, tests)["rounds"]["round_2"]["gate"][
        "ok"
    ]
    steps, rounds, logs, setup, tests = session()
    for x in rounds["round_1"]["cells"][1]["runs"][0]["samples"][:3]:
        x["text"] = "Different from the start"
    g = s.score(steps, rounds, logs, setup, tests)["rounds"]["round_1"]["gate"]
    assert (g["identical"], g["prefix_equal"], g["ok"]) == (29, 29, False)


def test_a_b_run_above_its_neighbour_is_no_saving():
    steps, rounds, logs, setup, tests = session()
    steps["step_on_2"]["summary"]["1"]["window_busy_ms"]["mean"] = 54.0
    res = s.score(steps, rounds, logs, setup, tests)
    assert not res["items"]["4_busy_pairs_positive_both_ranks"]
    assert res["verdict"] == "no measurable saving"


def test_a_small_saving_is_no_saving():
    steps, rounds, logs, setup, tests = session()
    for k in s.ON_STEPS:
        for rk in ("0", "1"):
            steps[k]["summary"][rk]["window_busy_ms"]["mean"] += 1.0
    res = s.score(steps, rounds, logs, setup, tests)
    assert res["busy_saved_ms"] == pytest.approx(0.4)
    assert res["items"]["4_busy_pairs_positive_both_ranks"]
    assert res["verdict"] == "no measurable saving"
    assert not res["items"]["3_busy_saved_in_band"]


def test_the_saving_is_the_mean_of_a_less_the_mean_of_b():
    steps, rounds, logs, setup, tests = session()
    # a linear drift added to every run cancels
    for i, k in enumerate(s.STEPS):
        for rk in ("0", "1"):
            steps[k]["summary"][rk]["window_busy_ms"]["mean"] -= 0.5 * i
    res = s.score(steps, rounds, logs, setup, tests)
    assert res["busy_saved_ms"] == pytest.approx(1.4)


@pytest.mark.parametrize(
    "where,val,item",
    [
        ("step_off_1", 1.19, "2_gather_kernel_time"),
        ("step_off_2", 2.01, "2_gather_kernel_time"),
        ("step_on_2", 0.21, "2_gather_kernel_time"),
    ],
)
def test_the_gather_band(where, val, item):
    steps, rounds, logs, setup, tests = session()
    for rk in ("0", "1"):
        steps[where]["summary"][rk]["window_kind_ms"]["allgather"] = val
    assert not s.score(steps, rounds, logs, setup, tests)["items"][item]
    for rk in ("0", "1"):
        steps[where]["summary"][rk]["window_kind_ms"]["allgather"] = {
            1.19: 1.2,
            2.01: 2.0,
            0.21: 0.2,
        }[val]
    assert s.score(steps, rounds, logs, setup, tests)["items"][item]


def test_served_bands_and_round_signs():
    steps, rounds, logs, setup, tests = session()
    # round 2: B slower than A
    for r in rounds["round_2"]["cells"]:
        if s.arm(r["server"]) == s.ON:
            for x in r["runs"]:
                x["tpot_p50_ms"] = 58.0
    res = s.score(steps, rounds, logs, setup, tests)
    assert res["tpot_saved_by_round_ms"]["round_2"] < 0
    assert not res["items"]["6_tpot_saved_in_band_and_both_rounds"]
    assert res["served_verdict"] == "not measurably faster served"


def test_arms_and_heads():
    base = "nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2"
    assert s.arm(base) == s.OFF and s.arm(base + "+local_argmax") == s.ON
    assert s.arm("vllm/cuda+tp2+kv576-nopc") is None and s.arm(base + "+x") is None
    assert s.heads(_log(s.ON)) == {
        "0": ["LocalArgmaxHead", "VocabParallelHead"],
        "1": ["LocalArgmaxHead", "VocabParallelHead"],
    }
    assert s.heads_ok(s.heads(_log(s.ON)), s.ON) and s.heads_ok(
        s.heads(_log(s.OFF)), s.OFF
    )
    assert not s.heads_ok(s.heads(_log(s.ON)), s.OFF)
    assert not s.heads_ok(s.heads(None), s.OFF)


def test_load_dir_and_main_read_what_the_script_writes(tmp_path, capsys):
    steps, rounds, logs, setup, _ = session()
    for k, v in {**steps, **rounds}.items():
        (tmp_path / f"{k}.json").write_text(json.dumps(v))
        (tmp_path / f"{k}.result.json").write_text(
            json.dumps({"smi_start": "2026/12/24 01:00:00.000", "smi_end": "2026/12/24 01:05:00.000"})
        )  # fmt: skip
    for k, v in logs.items():
        (tmp_path / "logs" / k).mkdir(parents=True)
        for n, text in v.items():
            (tmp_path / "logs" / k / n).write_text(text)
    (tmp_path / "setup.result.json").write_text(json.dumps(setup))
    (tmp_path / "tests.result.json").write_text(json.dumps({"ok": True}))
    rows = [
        f"2026/12/24 01:0{m}:00.000, {g}, 1200, 5000, 65.0, 70, 0x0000000000000004, P0"
        for m in range(3) for g in (0, 1)
    ]  # fmt: skip
    (tmp_path / "gpu.csv").write_text("\n".join(rows) + "\n")
    got = s.score(*s.load_dir(str(tmp_path)))
    want = s.score(*session())
    assert {k: v for k, v in got.items() if k != "clocks"} == {
        k: v for k, v in want.items() if k != "clocks"
    }
    assert got["clocks"]["step_on_1"]["0"]["sm_mhz_mean"] == 1200.0
    assert got["clocks"]["round_2"]["1"]["throttle_seen"] == ["sw_power_cap"]
    out = tmp_path / "summary.json"
    assert s.main([str(tmp_path), "--out", str(out)]) == 0
    assert "verdict: saves GPU time; busy saved 1.40 ms" in capsys.readouterr().out
    assert json.loads(out.read_text())["verdict"] == "saves GPU time"


def test_a_half_written_file_reads_as_missing(tmp_path):
    (tmp_path / "step_on_1.json").write_text('{"exitcodes": [0, 0], "summ')
    steps, *_ = s.load_dir(str(tmp_path))
    assert steps["step_on_1"] is None


# --- the served arm ------------------------------------------------------------


def test_the_local_argmax_arm_is_the_default_tp_arm_with_the_switch_on():
    a = compare.parse_args(
        ["--servers", "nanoserve_default_tp", "nanoserve_default_tp_la",
         "--workload", "short", "--max-tokens", "128", "--tp", "2"]
    )  # fmt: skip
    off = compare.server_spec("nanoserve_default_tp", a, 32)
    on = compare.server_spec("nanoserve_default_tp_la", a, 32)
    assert on.cmd == off.cmd
    assert on.env == {**off.env, "NANOSERVE_TP_LOCAL_ARGMAX": "1"}
    assert "NANOSERVE_TP_LOCAL_ARGMAX" not in off.env
    assert on.name == off.name + "+local_argmax"
    assert s.arm(off.name) == s.OFF and s.arm(on.name) == s.ON
    assert "nanoserve_default_tp_la" in compare.SERVERS


# --- the step profiler's new fields, two CPU processes -------------------------


def _profile(tmp_path, monkeypatch, on):
    from bench import tp_stepprof

    # explicit both ways: the default is on at two ranks since the second
    # session (docs/tp_argmax_alt_t4.md, "The default")
    monkeypatch.setenv("NANOSERVE_TP_LOCAL_ARGMAX", "1" if on else "0")
    out = tmp_path / f"{'on' if on else 'off'}.json"
    rc = tp_stepprof.main(
        ["--tiny", "--device", "cpu", "--batch", "4", "--max-tokens", "12",
         "--window-start", "3", "--window-steps", "4", "--out", str(out), "--timeout", "300"]
    )  # fmt: skip
    assert rc == 0
    return json.loads(out.read_text())


def test_the_profiler_records_the_switch_its_steps_and_its_tokens(
    tmp_path, monkeypatch
):
    on = _profile(tmp_path, monkeypatch, True)
    off = _profile(tmp_path, monkeypatch, False)
    r_on, r_off = on["ranks"]["0"], off["ranks"]["0"]
    assert r_on["local_argmax"] and not r_off["local_argmax"]
    assert r_on["ids_steps"] == 3 * (12 - 1) and r_off["ids_steps"] == 0
    # no CUDA graphs on CPU: no replays of either recording
    assert r_on["alt_steps"] == r_off["alt_steps"] == 0
    assert [on["ranks"][k]["lm_head_after"] for k in ("0", "1")] == [
        "LocalArgmaxHead"
    ] * 2
    assert [off["ranks"][k]["lm_head_after"] for k in ("0", "1")] == [
        "VocabParallelHead"
    ] * 2
    assert len(r_on["tokens"]) == 4 and all(len(t) == 12 for t in r_on["tokens"])
    assert r_on["tokens"] == r_off["tokens"]


def test_the_state_counts_replays_of_the_alternate_recording():
    src = (ROOT / "server" / "paged_exec.py").read_text()
    assert "self.alt_steps = 0" in src
    assert re.search(
        r"logits = g\.step\(B, last, lens_t\.unsqueeze\(1\), tables_t, lens_t, alt=alt\)\n"
        r"\s+self\.graph_steps \+= 1\n\s+self\.alt_steps \+= bool\(alt\)",
        src,
    )


# --- the kernel script and the prediction --------------------------------------


def test_the_script_runs_a_b_b_a_then_both_orders_served():
    m = _script()
    assert list(m.STEPS) == list(s.STEPS)
    assert [m.STEPS[k]["NANOSERVE_TP_LOCAL_ARGMAX"] for k in m.STEPS] == [
        "0",
        "1",
        "1",
        "0",
    ]
    assert list(m.ROUNDS) == list(s.ROUNDS)
    assert m.ROUNDS["round_1"] == "nanoserve_default_tp nanoserve_default_tp_la"
    assert m.ROUNDS["round_2"] == "nanoserve_default_tp_la nanoserve_default_tp"
    assert m.ENV["NANOSERVE_TP_LOCAL_ARGMAX"] == "0"
    assert (
        m.ENV["NANOSERVE_GRAPH_PREFILL"] == "1" and m.ENV["NANOSERVE_FUSED_ATTN"] == "3"
    )
    src = SCRIPT.read_text()
    assert "vllm" not in src.lower().replace("vllm is\nnot installed", "")
    assert (
        "tests/test_tp_argmax.py" in m.TESTS
        and "tests/test_tp_local_argmax_t4.py" in m.TESTS
    )
    # the step runs come before the rounds, and the sampler before both
    main = src[src.index("def main()") :]
    assert main.index("SMI_CMD") < main.index("step_part(") < main.index("round_part(")
    assert main.index("stop.start()") < main.index("sh(")


def test_the_budget_as_stated():
    m = _script()
    assert m.SESSION_S == 3420 and m.HARD_S == m.SESSION_S + 60 and m.SETUP_S == 900
    assert m.CAPS_S == {
        "tests": 480,
        **{k: 600 for k in m.STEPS},
        **{k: 1080 for k in m.ROUNDS},
    }
    flat = " ".join(DOC.split())
    assert f"`SESSION_S` is {m.SESSION_S:,} s ({m.SESSION_S / 3600:.2f} h)" in flat
    assert f"stops the session at {m.HARD_S:,} s" in flat
    assert f"Setup's steps share {m.SETUP_S} s" in flat
    worst = m.HARD_S + 20
    assert f"about {worst:,} s, {worst / 3600:.2f} session hours" in flat
    assert worst / 3600 <= 1.0


def _table():
    rows = {}
    for line in DOC.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 3 and cells[0].isdigit():
            rows[int(cells[0])] = (cells[1], cells[2])
    return rows


def test_the_prediction_states_the_scorers_bands():
    t = _table()
    assert sorted(t) == list(range(1, 8))
    assert len(s.score(*session())["items"]) == 7
    lo, hi = s.GATHER_OFF_BAND_MS
    assert (
        t[2][1]
        == f"each A run {lo} to {hi} ms; each B run at most {s.GATHER_ON_MAX_MS:.2f} ms"
    )
    assert t[3] == (
        "GPU busy time saved per step (A mean less B mean)",
        f"{s.BUSY_SAVED_BAND_MS[0]} to {s.BUSY_SAVED_BAND_MS[1]} ms",
    )
    assert t[5] == (
        "step wall time saved over the clean pass",
        f"{s.WALL_SAVED_BAND_MS[0]} to {s.WALL_SAVED_BAND_MS[1]} ms",
    )
    assert (
        t[6][1]
        == f"{s.TPOT_SAVED_BAND_MS[0]} to {s.TPOT_SAVED_BAND_MS[1]} ms, and positive in both rounds"
    )
    assert t[7][1] == f"{s.TOKS_RATIO_BAND[0]} to {s.TOKS_RATIO_BAND[1]}"
    assert t[1][1] == t[4][1] == "yes"
    flat = " ".join(DOC.split())
    assert f"at least {s.SAVES_MIN_MS} ms and item 4 holds" in flat
    assert f"the TPOT saving is at least {s.SAVES_MIN_MS} ms" in flat
    assert f"on all {s.IDS_STEPS} decode steps (3 passes of 127)" in flat
    assert s.IDS_STEPS == 3 * 127


def test_the_prediction_quotes_pr_109s_step_runs():
    flat = " ".join(DOC.split())
    d = json.loads((ROOT / "results/tp7b_gap/session/step_on.json").read_text())[
        "summary"
    ]
    k0, k1 = d["0"]["window_kind_ms"], d["1"]["window_kind_ms"]
    assert round(k0["allgather"], 3) == round(k1["allgather"], 3) == 1.562
    assert f"the gather: {k0['allgather']:.3f} ms of kernel time on each rank" in flat
    assert f"the argmax over the full logits: {k0['sampling']:.3f} ms" in flat
    assert f"{k0['other']:.3f} and {k1['other']:.3f} ms" in flat
    b0, b1 = d["0"]["window_busy_ms"]["mean"], d["1"]["window_busy_ms"]["mean"]
    assert f"the GPU busy for {b0:.1f} and {b1:.1f} ms in all" in flat
    offs = [
        json.loads((ROOT / f"results/tp7b_gap/session/{k}.json").read_text())["summary"]
        for k in ("step_off_1", "step_off_2")
    ]
    diffs = [
        offs[0][rk]["window_busy_ms"]["mean"] - offs[1][rk]["window_busy_ms"]["mean"]
        for rk in ("0", "1")
    ]
    assert f"differed by {min(diffs):.1f} to {max(diffs):.1f} ms in busy time" in flat
    w = offs[0]["0"]["clean_step_ms"]["mean"] - offs[1]["0"]["clean_step_ms"]["mean"]
    assert f"Step wall time moved by {w:.1f} ms" in flat
    tp = [
        r["tpot_p50_ms"]
        for k in ("round_1", "round_2", "round_3", "round_4")
        for c in json.loads((ROOT / f"results/tp7b_gap/session/{k}.json").read_text())[
            "cells"
        ]
        if c["server"].startswith("nanoserve/")
        for r in c["runs"]
    ]
    assert f"served TPOT spread {min(tp):.2f} to {max(tp):.2f} ms" in flat
    parts = [
        json.loads((ROOT / f"results/tp7b_gap/session/{k}.result.json").read_text())[
            "part_minutes"
        ]
        for k in ("step_off_1", "step_on", "step_off_2")
    ]
    assert f"PR 109's took {min(parts)} to {max(parts)}" in flat
    setup = json.loads(
        (ROOT / "results/tp7b_gap/session/setup.result.json").read_text()
    )
    assert f"PR 109's download took {setup['model_dl_s']} s" in flat


def test_the_scorer_imports_frozen_helpers_unchanged():
    from bench import tp7b_vllm_summary as v

    assert (v.GATE_IDENTICAL, v.GATE_PREFIX, v.PROMPTS) == (24, 30, 32)
    assert (v.RUNS, v.REQUESTS, v.MAX_TOKENS) == (3, 64, 128)
    flat = " ".join(DOC.split())
    assert (
        "at least 24 of 32 identical and 30 of 32 sharing their first 64 characters"
        in flat
    )


def test_a_pair_just_below_zero_on_one_rank_is_no_saving():
    """Item 4 needs every adjacent pair positive: a B run 0.05 ms above its
    neighbour on one rank fails it, and the per-step verdict with it."""
    steps, rounds, logs, setup, tests = session()
    a = steps["step_off_2"]["summary"]["1"]["window_busy_ms"]["mean"]
    steps["step_on_2"]["summary"]["1"]["window_busy_ms"]["mean"] = a + 0.05
    res = s.score(steps, rounds, logs, setup, tests)
    assert res["busy_pairs_ms"]["step_off_2-step_on_2"]["1"] == pytest.approx(-0.05)
    assert res["busy_saved_ms"] >= s.SAVES_MIN_MS
    assert not res["items"]["4_busy_pairs_positive_both_ranks"]
    assert res["verdict"] == "no measurable saving"
    # and exactly zero is not positive either
    steps["step_on_2"]["summary"]["1"]["window_busy_ms"]["mean"] = a
    res = s.score(steps, rounds, logs, setup, tests)
    assert not res["items"]["4_busy_pairs_positive_both_ranks"]


def test_failing_tests_leave_the_session_uncalled():
    steps, rounds, logs, setup, _ = session()
    for bad in (False, None):
        res = s.score(steps, rounds, logs, setup, bad)
        assert res["called"] is False and res["tests_ok"] is False
    assert s.score(*session())["called"] is True


def test_each_step_run_gets_its_own_switch(monkeypatch):
    """The step part runs bench.tp_stepprof with the switch at 1 for the B
    runs and 0 for the A runs, over the session's other settings; the rounds
    run with it at 0 in bench.compare's process, so arm A is off and arm B's
    server sets it."""
    m = _script()
    seen = []

    def sh(cmd, cap_s=None, cwd=None, env=None, log=None):
        seen.append((cmd, dict(env or {})))
        return 0

    monkeypatch.setattr(m, "sh", sh)
    monkeypatch.setattr(m, "clear_gpus", lambda: "")
    monkeypatch.setattr(m, "load", lambda p: {})
    monkeypatch.setattr(m, "emit", lambda name, obj: None)
    for name, env in m.STEPS.items():
        m.step_part(name, env, "/m")
    for name, servers in m.ROUNDS.items():
        m.round_part(name, servers, "/m")
    steps = [(c, e) for c, e in seen if "bench.tp_stepprof" in c]
    rounds = [(c, e) for c, e in seen if "bench.compare" in c]
    assert [e["NANOSERVE_TP_LOCAL_ARGMAX"] for _, e in steps] == ["0", "1", "1", "0"]
    for c, e in steps:
        assert e["NANOSERVE_GRAPH_PREFILL"] == "1" and e["NANOSERVE_FUSED_ATTN"] == "3"
        assert "--model /m --out" in c
    assert [e["NANOSERVE_TP_LOCAL_ARGMAX"] for _, e in rounds] == ["0", "0"]
    assert "--servers nanoserve_default_tp nanoserve_default_tp_la " in rounds[0][0]
    assert "--servers nanoserve_default_tp_la nanoserve_default_tp " in rounds[1][0]


def test_the_state_counts_each_replay_of_the_ids_recording():
    """alt_steps by value, with a stub graph on CPU: every all-greedy step
    replays the ids recording once, a step with a sampled row none."""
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

    def mk(i, t, n):
        return Request(
            i,
            "hello there",
            SamplingParams(max_tokens=n, temperature=t, ignore_eos=True),
        )

    st.add([mk(0, 0.0, 6), mk(1, 0.9, 3), mk(2, 0.0, 6)])
    V = runner.model.lm_head.out_features
    lin = nn.Linear(runner.model.lm_head.in_features, V, bias=False)
    runner.model.lm_head = ta.LocalArgmaxHead(VocabParallelHead(lin, 0, 1, None), 0)
    st.local_argmax = True
    st._graphed = StubGraphs(V)
    while st.size:
        done = sorted(st.step())
        if done:
            st.evict(done)
    assert st.graph_steps == 5 and st.ids_steps == 3 and st.alt_steps == 3
    assert st.alt_steps == sum(st._graphed.alts)


def test_the_pushed_prediction_is_a_byte_prefix():
    import hashlib

    raw = (ROOT / "docs" / "tp_local_argmax_t4.md").read_bytes()
    assert hashlib.sha256(raw[:9086]).hexdigest() == (
        "f3608e256f288ce352cb952fdd26364d191cc045b80152cd35b366396fca4626"
    )
    add = raw[9086:].decode()
    assert add.startswith(
        "\n## Addendum (2026-12-23, before the session, after Verifier 2's review)"
    )
    assert "Nothing in the prediction,\nthe bands or the verdicts changes." in add


def test_the_addendums_figures():
    add = " ".join(DOC[DOC.index("## Addendum (2026-12-23") :].split())
    assert 2 * 76032 == 152064 and f"{32 * 76032 * 2 / 1e6:.1f} MB" == "4.9 MB"
    assert "should read 152,064, Qwen2.5-7B's head (2 × 76,032 on two ranks)" in add
    assert f"a tok/s ratio of about {57.5 / (57.5 - 0.5):.3f}" in add
    assert f"a little under item 7's {s.TOKS_RATIO_BAND[0]}" in add


# --- the outcome ---------------------------------------------------------------

SESS = ROOT / "results" / "tp_local_argmax_t4" / "session"
CLEARED = "4257aec1a8c82d69dddac5d1c9782132baca8b16"


def _summary():
    return json.loads(
        (ROOT / "results" / "tp_local_argmax_t4" / "summary.json").read_text()
    )


def _out():
    return DOC[DOC.index("## The outcome (2026-12-23)") :]


def test_the_scorer_script_and_prediction_are_the_cleared_bytes():
    import hashlib

    def sha(b):
        return hashlib.sha256(b).hexdigest()

    assert sha((ROOT / "bench" / "tp_local_argmax_summary.py").read_bytes()) == (
        "31c9573667bb0cdb3eebb335e9768f24a0e2c13978790b02849cb156a010ac83"
    )
    assert sha(SCRIPT.read_bytes()) == (
        "242157cf88efc743bee3a6fb746debd6249ab5adb8259fa8d88433e27a5b71d4"
    )
    raw = (ROOT / "docs" / "tp_local_argmax_t4.md").read_bytes()
    assert sha(raw[:10830]) == (
        "2ea813828e4ef1a2ed8b3eacb4ce5d17d4cdb290d8007a4abb9a454e71e6e430"
    )
    assert raw[10830:].startswith(b"\n## The outcome (2026-12-23)")


def test_the_committed_summary_is_the_scorers_output_on_the_session():
    got = s.score(*s.load_dir(str(SESS)))
    assert json.loads(json.dumps(got, sort_keys=True)) == _summary()


def test_the_session_ran_the_cleared_commit_to_the_end():
    st = json.loads((SESS / "setup.result.json").read_text())
    assert st["sha"] == st["sha_pinned"] == CLEARED and st["dirty"] == ""
    assert st["gpus"] == "2" and st["gpu"] == "Tesla T4"
    t = json.loads((SESS / "tests.result.json").read_text())
    assert t["ok"] and t["last"].startswith("162 passed")
    for k in (*s.STEPS, *s.ROUNDS):
        d = json.loads((SESS / f"{k}.result.json").read_text())
        assert d["rc"] == 0 and d["gpu_left_after"] == ""
    k = (SESS / "kernel.log").read_text()
    assert "HARD STOP" not in k and "ALL DONE in 33.8 min" in k
    stamps = [float(x) for x in re.findall(r'"time":([0-9.]+)', k)]
    out = " ".join(_out().split())
    assert f"it ran {stamps[-1]:,.1f} s, {stamps[-1] / 3600:.2f} session hours" in out
    assert "162 passed" in out


def test_the_outcome_table_as_scored():
    sm, out = _summary(), " ".join(_out().split())
    assert sm["called"] and sm["verdict"] == "no measurable saving"
    assert sm["served_verdict"] == "faster served" and sm["items_hit"] == 3
    assert [k for k, v in sm["items"].items() if v] == [
        "1_called",
        "6_tpot_saved_in_band_and_both_rounds",
        "7_tok_s_ratio_in_band",
    ]
    t = {}
    for line in _out().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and cells[0].isdigit():
            t[int(cells[0])] = cells
    assert sorted(t) == list(range(1, 8))
    for i, (k, v) in enumerate(sm["items"].items(), 1):
        assert t[i][4] == ("yes" if v else "no"), i
    g = sm["allgather_ms"]
    assert t[2][3] == (
        f"A {g['step_off_1']:.3f} and {g['step_off_2']:.3f} ms; "
        f"B {g['step_on_1']:.3f} and {g['step_on_2']:.3f} ms"
    )
    assert t[3][3] == f"{sm['busy_saved_ms']:.2f} ms"
    p1, p2 = (
        sm["busy_pairs_ms"]["step_off_1-step_on_1"],
        sm["busy_pairs_ms"]["step_off_2-step_on_2"],
    )
    assert max(p1.values()) < 0 < min(p2.values())
    assert t[4][3] == (
        f"first pair {-p1['0']:.2f} and {-p1['1']:.2f} ms above; "
        f"second {p2['0']:.2f} and {p2['1']:.2f} ms below"
    )
    assert t[5][3] == f"{sm['wall_saved_ms']:.2f} ms"
    r = sm["tpot_saved_by_round_ms"]
    assert (
        t[6][3]
        == f"{sm['tpot_saved_ms']:.2f} ms ({r['round_1']:.2f} and {r['round_2']:.2f})"
    )
    assert t[7][3] == f"{sm['tok_s_ratio']:.3f}"
    i1, i2 = (sm["rounds"][k]["gate"]["identical"] for k in s.ROUNDS)
    assert f"({i1} and {i2} of 32 identical)" in out
    assert f"on all {s.IDS_STEPS} decode steps" in out
    for k in s.STEPS:
        assert sm["steps"][k]["ids_steps"] == sm["steps"][k]["alt_steps"]


def _served(sm, key):
    return {
        a: [x for r in sm["rounds"].values() for x in r[key][a]] for a in (s.OFF, s.ON)
    }


def test_the_served_ranges_and_clocks_as_quoted():
    import statistics

    sm, out = _summary(), " ".join(_out().split())
    tp, ts, ck = (
        _served(sm, k) for k in ("tpot_runs_ms", "tok_s_runs", "gpu0_sm_mhz_runs")
    )
    assert max(tp[s.ON]) < min(tp[s.OFF]) and max(ts[s.OFF]) < min(ts[s.ON])
    assert (
        f"B's six runs ranged {min(tp[s.ON]):.2f} to {max(tp[s.ON]):.2f} ms against A's "
        f"{min(tp[s.OFF]):.2f} to {max(tp[s.OFF]):.2f}"
    ) in out
    assert (
        f"B ranged {min(ts[s.ON]):.1f} to {max(ts[s.ON]):.1f} against A's "
        f"{min(ts[s.OFF]):.1f} to {max(ts[s.OFF]):.1f}"
    ) in out
    a, b = statistics.fmean(ck[s.OFF]), statistics.fmean(ck[s.ON])
    assert b < a and f"({b:,.0f} against {a:,.0f} MHz)" in out
    for v in sm["tpot_saved_by_round_ms"].values():
        assert v > 0


def test_the_kernel_reading_outside_the_scorer():
    import statistics

    out = " ".join(_out().split())
    K = {k: json.loads((SESS / f"{k}.json").read_text())["summary"] for k in s.STEPS}

    def arm_mean(runs, f):
        return statistics.fmean(
            statistics.fmean(f(K[k][rk]) for rk in ("0", "1")) for k in runs
        )

    def kind(x):
        return lambda v: v["window_kind_ms"].get(x, 0.0)

    saved = {
        x: arm_mean(s.OFF_STEPS, kind(x)) - arm_mean(s.ON_STEPS, kind(x))
        for x in ("allgather", "other", "sampling")
    }
    changed = sum(saved.values())
    rest_kinds = sorted(
        {x for k in K for rk in K[k] for x in K[k][rk]["window_kind_ms"]} - set(saved)
    )

    def rest(v):
        return sum(v["window_kind_ms"].get(x, 0.0) for x in rest_kinds)

    per_run = {
        k: statistics.fmean(rest(K[k][rk]) for rk in ("0", "1")) for k in s.STEPS
    }
    drift = arm_mean(s.ON_STEPS, rest) - arm_mean(s.OFF_STEPS, rest)
    sm = _summary()
    assert (
        f"{arm_mean(s.OFF_STEPS, kind('allgather')):.2f} to {arm_mean(s.ON_STEPS, kind('allgather')):.2f} ms a step"
        in out
    )
    assert (
        f'"other" kernels fell by {saved["other"]:.2f} ms and the argmax by {saved["sampling"]:.2f} ms'
        in out
    )
    assert f"cost {changed:.2f} ms a step less in B" in out
    order = ("step_off_1", "step_on_1", "step_on_2", "step_off_2")
    assert (
        f"took {per_run[order[0]]:.2f} ms a step in the first A run, then "
        f"{per_run[order[1]]:.2f}, {per_run[order[2]]:.2f} and {per_run[order[3]]:.2f}"
    ) in out
    assert (
        f"{drift:.2f} ms a step slower than A's, and {changed:.2f} less {drift:.2f} is the measured {sm['busy_saved_ms']:.2f}"
        in out
    )
    assert changed - drift == pytest.approx(sm["busy_saved_ms"], abs=0.005)
    assert (
        round(saved["allgather"], 1) == 0.9 and "about 0.9 ms of GPU time a step" in out
    )
    # temperatures and busy clocks per run, from gpu.csv
    rows = s.read_gpu_csv((SESS / "gpu.csv").read_text())
    peaks, busy0 = [], {}
    for k in order:
        d = json.loads((SESS / f"{k}.result.json").read_text())
        w = [x for x in rows if d["smi_start"] <= x["t"] <= d["smi_end"]]
        peaks.append(max(x["temp_c"] for x in w if x["gpu"] == 0))
        b = [
            x for x in w if x["gpu"] == 0 and x["pstate"] == "P0" and x["power_w"] > 40
        ]
        busy0[k] = statistics.fmean(x["sm_mhz"] for x in b)
    assert peaks[:3] == [68.0, 76.0, 80.0] and peaks[3] == 80.0
    assert "peak 68 °C in the first run, 76 °C in the second, 80 °C after" in out
    later = [busy0[k] for k in order[1:]]
    assert (
        f"{busy0[order[0]]:,.0f} MHz in the first run and {min(later):,.0f} to {max(later):,.0f} after"
    ) in out
    # the later runs' clocks against their untouched kernel time, run by run
    r2, r3 = order[1], order[2]
    assert busy0[r2] < busy0[r3] and per_run[r2] < per_run[r3]
    assert (
        f"the second run took {per_run[r2]:.2f} ms at {busy0[r2]:,.0f} MHz, the third "
        f"{per_run[r3]:.2f} ms at {busy0[r3]:,.0f} MHz"
    ) in out
    assert 'the evidence supports "the first run ran cooler and faster"' in out
    # the label that keeps the reading out of the scored claims
    assert "That is an explanation, not the scored result." in out


def test_the_gather_paragraph_against_pr_109():
    """Everything comparable matched PR 109's split-head run; the
    all-reduce was faster too; no cause is claimed."""
    out = " ".join(_out().split())
    old = ROOT / "results" / "tp7b_gap" / "session"
    a109 = json.loads((old / "step_on.json").read_text())
    runs = {k: json.loads((SESS / f"{k}.json").read_text()) for k in s.STEPS}
    for d in runs.values():
        assert d["torch"] == a109["torch"]
        for k in ("batch", "max_tokens", "num_blocks", "window_start", "window_steps"):
            assert d["args"][k] == a109["args"][k]
    assert f"torch {a109['torch']}" in out

    def gather_kernels(d):
        return [
            (x["name"].split("(")[0], x["count"])
            for x in d["ranks"]["0"]["window"]["top_kernels"]
            if x["kind"] == "allgather"
        ]

    g = gather_kernels(a109)
    assert (
        g
        == gather_kernels(runs["step_off_1"])
        == [("ncclDevKernel_AllGather_RING_LL", 20)]
    )
    assert "(`ncclDevKernel_AllGather_RING_LL`, 20 launches in the window)" in out
    logs = [(d / "nvidia-smi.log").read_text() for d in (SESS, old)]
    drv = [re.search(r"Driver Version: *([\d.]+)", t).group(1) for t in logs]
    topo = [re.search(r"^GPU0\t X \t(\w+)", t, re.M).group(1) for t in logs]
    assert drv[0] == drv[1] and topo == ["PHB", "PHB"]
    assert f"the driver ({drv[0]}) and the GPU topology (PHB)" in out
    here = [
        d["summary"][rk]["window_kind_ms"]["allreduce"]
        for d in runs.values()
        for rk in ("0", "1")
    ]  # noqa: E501
    then = [a109["summary"][rk]["window_kind_ms"]["allreduce"] for rk in ("0", "1")]
    assert max(here) < max(then) and min(here) < min(then)
    assert (
        f"{min(here):.1f} to {max(here):.1f} ms a step across ranks and runs, against "
        f"{min(then):.1f} and {max(then):.1f} ms"
    ) in out
    assert "The cause is not known." in out


def test_the_switch_stays_off(monkeypatch):
    """This session's decision, as its doc states it, and the switch off in
    the session itself. The code's default changed later, after the second
    session (docs/tp_argmax_alt_t4.md, "The default"; tests/test_tp_argmax.py
    pins it)."""
    from server import tp_argmax

    assert "**The switch stays off by default.**" in _out()
    setup = json.loads(
        (ROOT / "results/tp_local_argmax_t4/session/setup.result.json").read_text()
    )
    assert setup["local_argmax_on"] == "False"
    monkeypatch.setenv(tp_argmax.ENV, "0")
    assert tp_argmax.local_argmax_on(2) is False


def test_the_readme_states_both_verdicts():
    full = " ".join((ROOT / "README.md").read_text().split())
    i = full.index("- **The local argmax for greedy steps under tensor parallel")
    readme = full[i : full.index("- **On a 7B model on one L4", i)]  # the bullet
    # the host and the model, in the bullet
    assert "On Qwen2.5-7B on Kaggle's two T4s, nanoserve against itself" in readme
    sm = _summary()
    tp, ts = _served(sm, "tpot_runs_ms"), _served(sm, "tok_s_runs")
    g = sm["allgather_ms"]
    r1, r2 = (sm["tpot_saved_by_round_ms"][k] for k in s.ROUNDS)
    assert (
        "The local argmax for greedy steps under tensor parallel is on by default at two ranks"
        in readme
    )

    # against nanoserve (tests/readme_numbers.json): savings, the tok/s ratio
    # and the switch-off figures round down; the switch-on figures round up
    def down(v, fmt="{:.2f}"):
        return directed(v, fmt, "down")

    def up(v):
        return directed(v, "{:.2f}", "up")

    assert (
        f"TPOT p50 fell {down(sm['tpot_saved_ms'])} ms "
        f"({down(r1)} and {down(r2)} by order), to "
        f"{up(min(tp[s.ON]))} to {up(max(tp[s.ON]))} ms from {down(min(tp[s.OFF]))} to "
        f"{down(max(tp[s.OFF]))}, and tok/s rose {down(sm['tok_s_ratio'], '{:.3f}')}x"
    ) in readme
    a = (g["step_off_1"] + g["step_off_2"]) / 2
    b = (g["step_on_1"] + g["step_on_2"]) / 2
    assert f"the gather's kernel time fell from {down(a)} to {up(b)} ms" in readme
    assert (
        f'frozen verdict is "{sm["verdict"]}", with {down(sm["busy_saved_ms"])} ms of GPU time saved'
    ) in readme
    assert (
        f"The prediction held {sm['items_hit']} of {len(sm['items'])} items" in readme
    )
    assert min(ts[s.ON]) > max(ts[s.OFF])
    assert max(tp[s.ON]) < min(tp[s.OFF]) and "The ranges do not overlap." in readme
    # the drift reading, stated as what the evidence points to, in its order
    assert (
        "The evidence points to the first (switch-off) run running cooler and "
        "faster than the three after it."
    ) in readme
