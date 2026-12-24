"""The EAGLE check's scorer (bench/spec_eagle_check_summary.py), its Kaggle
wrapper (scripts/kaggle_spec_eagle.py) and the prediction's doc
(docs/spec_eagle_check_t4.md): the round model, each band's edges, what
voids a session, the go line, and that the doc states the constants."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import pathlib
import re
import time

import pytest

from bench import spec_eagle_check_summary as ss

ROOT = pathlib.Path(__file__).resolve().parents[1]
PIN = "a" * 40


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


kg = _load("kaggle_spec_eagle")
sc = _load("spec_eagle_check")


def _cell(ms, n=30):
    return {"median": ms, "p10": ms - 0.01, "p90": ms + 0.01, "n": n}


def _replay(tokens_per_round: dict, seqs=3, max_tokens=128):
    """A replay group whose tokens / rounds is the given figure at each k
    (rounds chosen so the division is exact enough to land on it)."""
    n = seqs * (max_tokens - 1)
    out = {}
    for k in ss.KS:
        rounds = round(n / tokens_per_round[k])
        out[str(k)] = {
            "rounds": rounds,
            "tokens": n,
            "accept_at": [[0, 0]] * k,
            "tokens_per_round": n / rounds,
        }
    return out


def session(
    plain=15.8,
    table=14.7,
    head=1.7,
    verify=(15.0, 15.4, 16.0, 16.1, 16.5, 16.6, 16.7),
    tokens=None,
    again=None,
):
    tokens = tokens or {2: 2.4, 3: 2.8, 4: 3.0, 5: 3.1, 6: 3.2}

    def env():  # one dict a file, as two files would be
        return {"git": PIN[:7], "git_dirty": False}

    return {
        "setup": {
            "sha": PIN,
            "dirty": "",
            "rc_checkout": 0,
            "rc_sync": 0,
            "gpu": "Tesla T4",
        },
        "tests": {"ok": True, "rc": 0},
        "summary": {"rc": {"tests": 0, "costs": 0, "dry": 0, "check": 0}},
        "costs": {
            "environment": env(),
            "reps": 30,
            "plain_step_ms": _cell(plain),
            "gemv": {"entries": 12, "default": True, "modules": 5, "notes": []},
            "plain_step_table_ms": _cell(table),
            "verify_table_ms": {str(i + 1): _cell(v) for i, v in enumerate(verify)},
            "head_gemv": {"entries": 12, "default": True, "modules": 3, "notes": []},
            "head_step_ms": _cell(head),
            "plain_step_table_again_ms": _cell(table if again is None else again),
        },
        "result": {
            "environment": env(),
            "args": {
                "train_code": 2400,
                "train_sql": 1200,
                "train_prose": 1200,
                "max_tokens": 128,
                "max_steps": 0,
                "train_seconds": 1200.0,
            },
            "data": {
                "picked": {
                    "code": {"available": 20022, "train": 2400, "held": 24},
                    "sql": {"available": 78577, "train": 1200, "held": 24},
                    "prose": {"available": 15011, "train": 1200, "held": 24},
                },
                "train_sequences": 4800,
                "train_near_scored": 0,
                "held_sequences": {"scored_code": 3, "held_code": 24},
                "teacher_forced_agreement_scored": 0.998,
            },
            "train": {"seconds": 1200.4},
            "replay": {
                "scored_code": _replay(tokens),
                "held_code": _replay({k: 2.0 for k in ss.KS}, seqs=24),
            },
        },
    }


def _tokens(d):
    return {k: d["result"]["replay"]["scored_code"][str(k)] for k in ss.KS}


# ------------------------------------------------------------ the model


def test_the_round_model_by_hand():
    d = session()
    s = ss.score(d, PIN)
    assert s["verdict"] == "go" and s["items_held"] == 6
    t = {k: v["tokens"] / v["rounds"] for k, v in _tokens(d).items()}
    # k = 4: four head steps with the fuse, a five-row verify, the rest
    r4 = 4 * (1.7 + 0.05) + 16.5 + 0.05
    assert s["model"]["by_k"][4]["round_ms"] == pytest.approx(r4)
    assert s["model"]["by_k"][4]["speedup"] == pytest.approx(14.7 * t[4] / r4)
    want = {
        k: 14.7
        * t[k]
        / (k * 1.75 + (15.0, 15.4, 16.0, 16.1, 16.5, 16.6, 16.7)[k] + 0.05)
        for k in ss.KS
    }
    best = max(want, key=want.get)
    assert s["model"]["best_k"] == best
    assert s["model"]["speedup"] == pytest.approx(want[best])
    # the same rounds against the plain step without the table
    assert s["model_vs_plain_without_table"]["speedup"] == pytest.approx(
        want[best] * 15.8 / 14.7
    )
    assert s["costs"]["table_saves_ms"] == pytest.approx(1.1)
    assert s["tokens_per_round"][4] == pytest.approx(t[4])
    # the other groups are modelled, not scored
    assert set(s["other_groups"]) == {"held_code"}
    assert s["other_groups"]["held_code"]["by_k"][2]["tokens_per_round"] == 2.0


def test_the_models_constants_are_pr_91s():
    """ROUND_MS is the rest of a round in PR 91's accounting; the target is
    the README row's; the model's margin covers its error there."""
    d = json.loads(
        (ROOT / "results/spec_compile_t4/session/cc/summary.json").read_text()
    )
    g = d["groups"]["code"]
    other = [v["accounting"]["ms"]["other"] for v in g["fixed"].values()]
    assert 0.04 <= min(other) and max(other) <= 0.06 and ss.ROUND_MS == 0.05
    assert g["target"] == ss.TARGET == 1.8
    errs = [abs(e) for e in _numbers(g["model_error"])]
    assert errs and max(errs) <= ss.MODEL_HIGH - 1


def _numbers(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from _numbers(v)
    elif isinstance(o, list):
        for v in o:
            yield from _numbers(v)
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield o


def test_the_plain_band_holds_pr_91s_step():
    d = json.loads((ROOT / "results/spec_compile_t4/summary.json").read_text())
    step = d["report"]["parts"]["cc"]["groups"]["code"]["gplain_step_ms"]
    assert ss.PLAIN_BAND[0] < step < ss.PLAIN_BAND[1]
    assert round(step, 2) == 15.8


# ------------------------------------------------------------ bands and the go line


@pytest.mark.parametrize(
    "item,kw,ok",
    [
        ("2", {"plain": 15.0}, True),
        ("2", {"plain": 16.6}, True),
        ("2", {"plain": 14.99}, False),
        ("2", {"plain": 16.61}, False),
        ("3", {"plain": 15.8, "table": 15.19}, True),
        ("3", {"plain": 15.8, "table": 15.21}, False),
        ("3", {"plain": 15.8, "table": 14.01}, True),
        ("3", {"plain": 15.8, "table": 13.99}, False),
        ("4", {"head": 1.2}, True),
        ("4", {"head": 2.6}, True),
        ("4", {"head": 1.19}, False),
        ("4", {"head": 2.61}, False),
    ],
)
def test_cost_bands_at_their_edges(item, kw, ok):
    s = ss.score(session(**kw), PIN)
    assert s["verdict"] != "void"
    assert s["items"][item] is ok


def test_the_tokens_band_at_its_edges():
    lo, hi = ss.TOKENS_BAND
    for rounds, ok in (
        (math.floor(381 / lo), True),  # the fewest tokens a round inside
        (math.floor(381 / lo) + 1, False),
        (math.ceil(381 / hi), True),  # the most inside
        (math.ceil(381 / hi) - 1, False),
    ):
        d = session()
        d["result"]["replay"]["scored_code"]["4"]["rounds"] = rounds
        t = 381 / rounds
        assert (lo <= t <= hi) is ok, (rounds, t)
        s = ss.score(d, PIN)
        assert s["verdict"] != "void" and s["items"]["5"] is ok


def _speedup_session(target: float):
    """One draft length carries the model: 3 tokens a round at k = 4 (the
    others yield one), and the table-on plain step set so the modelled
    speedup is `target`."""
    r4 = 4 * 1.75 + 16.5 + 0.05
    d = session(table=target * r4 / 3.0)
    d["result"]["replay"]["scored_code"] = {
        str(k): {"rounds": 381, "tokens": 381, "accept_at": []} for k in ss.KS
    }
    d["result"]["replay"]["scored_code"]["4"] = {
        "rounds": 127,
        "tokens": 381,
        "accept_at": [],
    }
    return d


@pytest.mark.parametrize(
    "speedup,verdict",
    [(ss.GO + 0.001, "go"), (ss.GO - 0.001, "no_go"), (1.0, "no_go"), (2.2, "go")],
)
def test_the_go_line(speedup, verdict):
    s = ss.score(_speedup_session(speedup), PIN)
    assert s["model"]["speedup"] == pytest.approx(speedup, abs=2e-4)
    assert s["verdict"] == verdict and s["model"]["best_k"] == 4


def test_exactly_at_the_go_line_and_the_target_is_enough(monkeypatch):
    s = ss.score(session(), PIN)
    x = s["model"]["speedup"]
    monkeypatch.setattr(ss, "GO", x)
    assert ss.score(session(), PIN)["verdict"] == "go"
    monkeypatch.setattr(ss, "GO", x + 1e-9)
    assert ss.score(session(), PIN)["verdict"] == "no_go"
    monkeypatch.setattr(ss, "TARGET", x / ss.MODEL_HIGH)
    got = ss.score(session(), PIN)
    assert got["target_by_model"] is (x >= ss.TARGET * ss.MODEL_HIGH)
    monkeypatch.setattr(ss, "TARGET", (x + 1e-6) / ss.MODEL_HIGH)
    assert ss.score(session(), PIN)["target_by_model"] is False
    monkeypatch.setattr(ss, "TARGET", (x - 1e-6) / ss.MODEL_HIGH)
    assert ss.score(session(), PIN)["target_by_model"] is True


def test_the_speedup_band_and_the_target_flag():
    lo, hi = ss.SPEEDUP_BAND
    for x, ok in (
        (lo + 0.001, True),
        (lo - 0.001, False),
        (hi - 0.001, True),
        (hi + 0.001, False),
    ):
        assert ss.score(_speedup_session(x), PIN)["items"]["6"] is ok
    need = ss.TARGET * ss.MODEL_HIGH
    assert need == pytest.approx(1.872)
    assert ss.score(_speedup_session(need + 0.001), PIN)["target_by_model"] is True
    assert ss.score(_speedup_session(need - 0.001), PIN)["target_by_model"] is False
    # go sits under the target: a go is a reason to train longer, not a result
    assert ss.GO < ss.TARGET < need
    assert lo < ss.GO < hi


def test_the_other_groups_are_modelled_against_the_same_baseline():
    """Table-on, as the scored group; they score nothing."""
    s = ss.score(session(), PIN)
    assert list(s["other_groups"]) == ["held_code"]
    g = s["other_groups"]["held_code"]
    for k in ss.KS:
        round_ms = s["model"]["by_k"][k]["round_ms"]
        assert g["by_k"][k]["speedup"] == pytest.approx(14.7 * 2.0 / round_ms)
    off = s["model_vs_plain_without_table"]
    assert off["speedup"] == pytest.approx(s["model"]["speedup"] * 15.8 / 14.7)


def test_the_best_draft_length_wins():
    d = session(tokens={2: 2.9, 3: 2.95, 4: 3.0, 5: 3.0, 6: 3.0})
    s = ss.score(d, PIN)
    assert s["model"]["best_k"] == 2
    by_k = s["model"]["by_k"]
    assert all(by_k[2]["speedup"] > by_k[k]["speedup"] for k in (3, 4, 5, 6))


# ------------------------------------------------------------ what voids a session


def _set(d, path, value):
    *keys, last = path
    for k in keys:
        d = d[k]
    if value is KeyError:
        del d[last]
    else:
        d[last] = value


VOIDS = [
    (("setup", "sha"), "b" * 40),
    (("setup", "sha"), PIN[:12]),
    (("setup", "dirty"), " M server/spec_eagle.py"),
    (("setup", "rc_checkout"), 1),
    (("setup", "rc_sync"), 1),
    (("setup", "gpu"), "Tesla P100-PCIE-16GB"),
    (("tests", "ok"), False),
    (("summary", "rc", "check"), 1),
    (("summary", "rc", "tests"), 1),
    (("summary", "rc", "tests"), KeyError),
    (("summary", "rc", "check"), 124),
    (("summary", "rc", "dry"), 1),
    (("summary", "rc", "costs"), KeyError),
    (("costs", "environment", "git"), "bbbbbbb"),
    (("costs", "environment", "git_dirty"), True),
    (("result", "environment", "git"), "bbbbbbb"),
    (("result", "environment", "git"), "aaa"),
    (("result", "environment", "git_dirty"), None),
    (("costs", "plain_step_ms"), KeyError),
    (("costs", "plain_step_table_ms"), KeyError),
    (("costs", "head_step_ms"), KeyError),
    (("costs", "head_step_ms", "n"), 5),
    (("costs", "head_step_ms", "median"), 0.0),
    (("costs", "verify_table_ms", "7"), KeyError),
    (("costs", "verify_table_ms", "3", "median"), None),
    (("costs", "gemv", "entries"), 0),
    (("costs", "head_gemv"), KeyError),
    (("result", "replay", "scored_code"), KeyError),
    (("result", "replay", "scored_code", "5"), KeyError),
    (("result", "replay", "scored_code", "4", "rounds"), 0),
    (("result", "replay", "scored_code", "4", "tokens"), 380),
    (("result", "data", "train_sequences"), 4799),
    (("result", "data", "teacher_forced_agreement_scored"), 0.98),
    (("result", "data", "teacher_forced_agreement_scored"), KeyError),
    (("result", "data", "held_sequences", "scored_code"), 0),
    (("result", "args", "max_steps"), 100),
    (("result", "train", "seconds"), 1100.0),
    (("result", "train", "seconds"), KeyError),
    # the session the doc states, not the file's own account of itself
    (("costs", "reps"), 3),
    (("costs", "reps"), KeyError),
    (("costs", "head_step_ms", "n"), 31),
    (("costs", "plain_step_table_again_ms"), KeyError),
    (("costs", "plain_step_table_again_ms", "n"), 29),
    (("result", "args", "train_code"), 2401),
    (("result", "args", "train_sql"), 0),
    (("result", "args", "train_prose"), 1199),
    (("result", "args", "max_tokens"), 16),
    (("result", "args", "train_seconds"), 60.0),
    (("result", "args", "train_seconds"), KeyError),
    (("result", "train", "seconds"), 1139.9),
    (("result", "data", "train_sequences"), 4801),
    (("result", "data", "picked"), KeyError),
    (("result", "data", "picked", "code", "train"), 4800),
    (("result", "data", "picked", "sql", "train"), 0),
    (("result", "data", "picked", "prose", "train"), 1199),
    (("result", "data", "train_near_scored"), 1),
    (("result", "data", "train_near_scored"), KeyError),
    (("result", "data", "train_near_scored"), None),
    (("result", "data", "held_sequences", "scored_code"), 1),
    (("result", "data", "held_sequences", "scored_code"), 4),
    (("result", "replay", "scored_code", "2", "tokens"), 380),
    (("result", "replay", "scored_code", "3", "tokens"), 382),
    (("result", "replay", "scored_code", "5", "tokens"), 10_000),
    (("result", "replay", "scored_code", "6", "tokens"), 381.0),
    (("result", "replay", "scored_code", "6", "rounds"), 382),
    (("tests", "ok"), 1),
    (("tests", "ok"), "yes"),
]


@pytest.mark.parametrize("path,value", VOIDS)
def test_what_voids_a_session(path, value):
    d = session()
    assert ss.score(d, PIN)["verdict"] == "go"
    _set(d, path, value)
    s = ss.score(d, PIN)
    assert s["verdict"] == "void" and s["items"]["1"] is False


def test_the_scorers_session_is_the_docs_and_the_wrappers():
    from bench.spec_draft_study import PROMPTS

    a = sc.parse_args(kg.CHECK_ARGS.split() + ["--out", "x"])
    assert ss.TRAIN_PROMPTS == {
        "code": a.train_code,
        "sql": a.train_sql,
        "prose": a.train_prose,
    }
    assert ss.TRAIN_SECONDS == a.train_seconds == 1200
    assert ss.MAX_TOKENS == a.max_tokens == 128
    assert f"--reps {ss.REPS} " in (ROOT / "scripts/kaggle_spec_eagle.py").read_text()
    assert ss.REPS == 30
    assert ss.SCORED_PROMPTS == len(PROMPTS["code"]) == 3
    assert ss.GROUP == "scored_code" and "code" in PROMPTS


def test_a_result_shaped_like_the_dry_part_is_void():
    """What the wrapper's dry part writes, renamed: 128 sequences and a
    minute of training, self-consistent, and not the session."""
    d = session()
    dry = sc.parse_args(kg.DRY_ARGS.split() + ["--out", "x"])
    r = d["result"]
    r["args"].update(
        train_code=dry.train_code,
        train_sql=dry.train_sql,
        train_prose=dry.train_prose,
        train_seconds=dry.train_seconds,
    )
    for g in ("code", "sql", "prose"):
        r["data"]["picked"][g]["train"] = getattr(dry, f"train_{g}")
    r["data"]["train_sequences"] = 128
    r["train"]["seconds"] = 60.2
    assert ss.score(d, PIN)["verdict"] == "void"


@pytest.mark.parametrize("k", ss.KS)
def test_the_replay_is_checked_at_every_draft_length(k):
    """Rounds between tokens / (k + 1) and tokens: a round commits 1 to
    k + 1 tokens."""
    fewest = math.ceil(381 / (k + 1))
    for rounds, ok in ((fewest, True), (fewest - 1, False), (381, True), (382, False)):
        d = session()
        d["result"]["replay"]["scored_code"][str(k)]["rounds"] = rounds
        assert (ss.score(d, PIN)["verdict"] != "void") is ok, (k, rounds)
    d = session()
    d["result"]["replay"]["scored_code"][str(k)]["tokens"] = 380
    assert ss.score(d, PIN)["verdict"] == "void"
    d = session()
    d["result"]["replay"]["scored_code"][str(k)]["rounds"] = 100.0
    assert ss.score(d, PIN)["verdict"] == "void"


def test_replay_ok_reads_whole_counts_only():
    def result(**over):
        g = {str(k): {"tokens": 381, "rounds": 127} for k in ss.KS}
        g["5"].update(over)
        return {"replay": {"scored_code": g}}

    assert ss.replay_ok(result(), 3) is True
    assert ss.replay_ok(result(), 2) is False  # 254 tokens wanted
    assert ss.replay_ok(result(rounds=127.0), 3) is False
    assert ss.replay_ok(result(tokens=381.0), 3) is False
    assert ss.replay_ok(result(rounds=None), 3) is False
    assert ss.replay_ok(result(tokens="381"), 3) is False
    assert ss.replay_ok({}, 3) is False


def test_the_two_baseline_cells_must_agree(monkeypatch):
    """The go line reads the first table-on plain cell; the second, timed
    after the head cell, only has to agree with it."""
    base = ss.score(session(), PIN)
    assert base["baseline_steady"] is True and base["costs"]["baseline_spread"] == 0
    assert ss.BASELINE_AGREE == 0.03
    for ratio, ok in ((1.029, True), (1.031, False), (0.971, True), (0.969, False)):
        s = ss.score(session(again=14.7 * ratio), PIN)
        assert s["baseline_steady"] is ok and s["items"]["1"] is ok, ratio
        assert (s["verdict"] != "void") is ok
        assert s["costs"]["baseline_spread"] == pytest.approx(abs(ratio - 1))
        # the scored figure is the first cell's either way
        assert s["model"]["speedup"] == base["model"]["speedup"]
        assert s["costs"]["plain_step_table_again_ms"] == pytest.approx(14.7 * ratio)
    # exactly at the bound agrees
    d = session(again=15.0)
    spread = ss.score(d, PIN)["costs"]["baseline_spread"]
    monkeypatch.setattr(ss, "BASELINE_AGREE", spread)
    assert ss.score(d, PIN)["baseline_steady"] is True
    monkeypatch.setattr(ss, "BASELINE_AGREE", spread - 1e-9)
    assert ss.score(d, PIN)["baseline_steady"] is False
    monkeypatch.undo()
    # one slow baseline cell no longer reads as a go: 99 ms against 14.7
    s = ss.score(session(table=99.0, again=14.7), PIN)
    assert s["model"]["speedup"] > 10 and s["verdict"] == "void"
    # and a slow second cell cannot void a session quietly: it is reported
    s = ss.score(session(again=16.0), PIN)
    assert s["verdict"] == "void" and s["items"]["2"] is True


OTHER_PIN = "0123456789abcdef" * 2 + "01234567"


def _repin(d, pin, git=None):
    d["setup"]["sha"] = pin
    for name in ("costs", "result"):
        d[name]["environment"]["git"] = pin[:7] if git is None else git
    return d


def test_the_pin_is_a_full_sha_and_the_files_git_is_its_prefix():
    assert ss.score(_repin(session(), OTHER_PIN), OTHER_PIN)["verdict"] == "go"
    assert (
        ss.score(_repin(session(), OTHER_PIN, OTHER_PIN[:12]), OTHER_PIN)["verdict"]
        == "go"
    )
    # a piece of the pin that is not its start
    d = _repin(session(), OTHER_PIN, OTHER_PIN[3:12])
    assert ss.score(d, OTHER_PIN)["verdict"] == "void"
    # a short sha, even when the pin given is the same short string
    for n in (7, 12, 39):
        d = _repin(session(), OTHER_PIN[:n])
        assert ss.score(d, OTHER_PIN[:n])["verdict"] == "void"


def test_band_edges_are_inside_each_band():
    for band in (
        ss.PLAIN_BAND,
        ss.TABLE_BAND,
        ss.HEAD_BAND,
        ss.TOKENS_BAND,
        ss.SPEEDUP_BAND,
    ):
        lo, hi = band
        assert ss._within(lo, band) and ss._within(hi, band)
        assert not ss._within(lo - 1e-9, band) and not ss._within(hi + 1e-9, band)
    assert not ss._within(None, ss.TOKENS_BAND)


def test_a_void_session_still_scores_nothing_as_held():
    s = ss.score({}, PIN)
    assert s["verdict"] == "void" and s["items_held"] == 0
    assert s["model"] is None and s["target_by_model"] is False
    assert ss.score(session(), None)["verdict"] == "void"
    assert ss.score(session(), PIN[:39] + "b")["verdict"] == "void"


def test_a_short_training_run_inside_the_margin_counts():
    d = session()
    d["result"]["train"]["seconds"] = 0.95 * 1200
    assert ss.score(d, PIN)["verdict"] == "go"
    d["result"]["data"]["teacher_forced_agreement_scored"] = ss.TF_AGREE
    assert ss.score(d, PIN)["verdict"] == "go"


def test_load_dir_and_main(tmp_path, capsys):
    d = session()
    (tmp_path / "check").mkdir()
    for name, rel in (
        ("setup", "setup.result.json"),
        ("tests", "tests.result.json"),
        ("summary", "summary.result.json"),
        ("costs", "check/costs.json"),
        ("result", "check/result.json"),
    ):
        (tmp_path / rel).write_text(json.dumps(d[name]))
    assert ss.load_dir(str(tmp_path)) == d
    out = tmp_path / "score.json"
    assert ss.main([str(tmp_path), "--pinned", PIN, "--out", str(out)]) == 0
    got = json.loads(out.read_text())
    assert got["verdict"] == "go" and got["pinned"] == PIN
    assert json.loads(capsys.readouterr().out) == got
    # a broken file is a missing one
    (tmp_path / "check/costs.json").write_text("{")
    (tmp_path / "tests.result.json").write_text("[]")
    assert set(ss.load_dir(str(tmp_path))) == {"setup", "summary", "result"}
    with pytest.raises(SystemExit):
        ss.main([str(tmp_path)])  # the pin is required


# ------------------------------------------------------------ the wrapper


def test_the_wrapper_runs_the_check_the_scorer_reads():
    assert kg.SHA == "__SHA__"
    assert "tests/test_spec_eagle.py" in kg.TESTS
    assert "tests/test_spec_draft_graph.py" in kg.TESTS
    assert set(kg.CAPS_S) == {"tests", "costs", "dry", "check"}
    assert sum(kg.CAPS_S.values()) <= 150 * 60
    a = sc.parse_args(kg.CHECK_ARGS.split() + ["--out", "x"])
    assert (a.part, a.train_code, a.train_sql, a.train_prose) == (
        "check", 2400, 1200, 1200,
    )  # fmt: skip
    assert (a.held, a.train_seconds, a.eval_every, a.max_steps) == (
        24,
        1200.0,
        300.0,
        0,
    )
    assert a.max_tokens == 128 and a.seed == 0
    assert a.chunk == 1024  # LM-head rows at once: what fits beside the 1.5B
    assert "pytest -q -rfEs " in kg.TESTS
    dry = sc.parse_args(kg.DRY_ARGS.split() + ["--out", "x"])
    assert dry.part == "check" and dry.train_seconds == 60.0
    assert (dry.train_code, dry.train_sql, dry.train_prose, dry.held) == (64, 32, 32, 4)
    # the costs and the files land where the scorer looks
    src = (ROOT / "scripts/kaggle_spec_eagle.py").read_text()
    assert '--part costs --reps 30 --out {d}"' in src and 'd = f"{OUT}/check"' in src
    assert 'run_check("check", f"{CHECK_ARGS} --save-head {HEAD}", "check")' in src
    assert set(kg.COST_CELLS) <= set(session()["costs"])


def test_the_wrapper_refuses_a_placeholder_sha(monkeypatch):
    for bad in ("__SHA__", "a" * 7, "a" * 39, "a" * 41, "g" * 40):
        monkeypatch.setattr(kg, "SHA", bad)
        with pytest.raises(SystemExit, match="40-hex"):
            kg.main()


def _costs_file():
    return {k: v for k, v in session()["costs"].items()}


def _fake_kernel(monkeypatch, tmp_path, rcs=None, tests_line="40 passed in 9.1s"):
    """The wrapper's main() with its commands replaced. rcs: exit code by
    part name (setup commands by a word in them); the rest return 0."""
    rcs = rcs or {}
    ran, emitted = [], {}
    out_dir = tmp_path / "out"
    # main() unsets variables in this process: have them put back afterwards
    for k in list(os.environ):
        if k.startswith(("UV_", "NANOSERVE_")) or k in kg.UNSET:
            monkeypatch.setenv(k, os.environ[k])
    monkeypatch.setattr(kg, "SHA", PIN)
    monkeypatch.setattr(kg, "OUT", str(out_dir))
    monkeypatch.setattr(kg, "BUNDLE", str(tmp_path / "bundle.tar.gz"))

    def part_of(cmd):
        if cmd == kg.TESTS:
            return "tests"
        if "--part costs" in cmd:
            return "costs"
        if f"--out {out_dir}/dry" in cmd:
            return "dry"
        if "--part check" in cmd:
            return "check"
        for word in (
            "nvidia-smi",
            "pip install",
            "git clone",
            "git checkout",
            "uv sync",
        ):
            if word in cmd:
                return word
        raise AssertionError(cmd)

    def sh(cmd, cap_s=None, cwd=kg.REPO, env=None, log=None):
        part = part_of(cmd)
        ran.append((part, cmd, cap_s))
        rc = rcs.get(part, 0)
        if part == "tests":
            pathlib.Path(log).write_text(f"....\n{tests_line}\n")
        if part == "costs" and rcs.get("costs file", True):
            (out_dir / "check").mkdir(exist_ok=True)
            (out_dir / "check" / "costs.json").write_text(json.dumps(_costs_file()))
        if part in ("dry", "check") and rc == 0:
            (out_dir / part).mkdir(exist_ok=True)
            (out_dir / part / "result.json").write_text(json.dumps(session()["result"]))
        return rc

    def emit(name, obj):
        emitted[name] = obj

    monkeypatch.setattr(kg, "sh", sh)
    monkeypatch.setattr(kg, "emit", emit)
    monkeypatch.setattr(
        kg, "out", lambda cmd, cwd=kg.REPO: PIN if "rev-parse" in cmd else ""
    )
    return ran, emitted


def test_the_wrappers_main_runs_every_part_under_its_cap(monkeypatch, tmp_path):
    for k in (
        "UV_PROJECT_ENVIRONMENT",
        "NANOSERVE_GEMV_TABLE",
        "VIRTUAL_ENV",
        "PIP_TARGET",
    ):
        monkeypatch.setenv(k, "x")
    monkeypatch.setenv("KEEP_ME", "1")
    ran, emitted = _fake_kernel(monkeypatch, tmp_path)
    assert kg.main() == 0
    # nothing set outside reaches the parts
    assert not [k for k in os.environ if k.startswith(("UV_", "NANOSERVE_"))]
    assert "VIRTUAL_ENV" not in os.environ and "PIP_TARGET" not in os.environ
    assert os.environ["KEEP_ME"] == "1"
    assert [p for p, _, _ in ran] == [
        "nvidia-smi", "pip install", "git clone", "git checkout", "uv sync",
        "tests", "costs", "dry", "check",
    ]  # fmt: skip
    by = {p: (cmd, cap) for p, cmd, cap in ran}
    assert f"git checkout -q {PIN}" in by["git checkout"][0]
    assert by["git clone"][0].startswith(f"rm -rf {kg.REPO} && git clone -q ")
    for part in ("tests", "costs", "dry", "check"):
        assert by[part][1] == kg.CAPS_S[part]
    assert all(cap is not None for _, _, cap in ran)
    out_dir = tmp_path / "out"
    assert by["costs"][0] == (
        f"{kg.CHECK} --part costs --reps 30 --out {out_dir}/check"
    )
    assert by["dry"][0] == (
        f"{kg.CHECK} {kg.DRY_ARGS} --data-cache {kg.DATA_CACHE} --out {out_dir}/dry"
    )
    assert by["check"][0] == (
        f"{kg.CHECK} {kg.CHECK_ARGS} --save-head {kg.HEAD}"
        f" --data-cache {kg.DATA_CACHE} --out {out_dir}/check"
    )
    assert emitted["setup"]["sha"] == PIN and emitted["setup"]["sha_pinned"] == PIN
    assert emitted["tests"]["ok"] is True and emitted["costs"]["ok"] is True
    assert emitted["costs"]["plain_step_table_again_ms"] == 14.7
    assert emitted["check"]["train_near_scored"] == 0
    assert emitted["summary"]["rc"] == {"tests": 0, "costs": 0, "dry": 0, "check": 0}
    assert emitted["summary"]["sha"] == PIN and "stopped" not in emitted["summary"]


def test_the_datasets_download_outside_the_kernels_output():
    assert kg.DATA_CACHE == "/tmp/hf_data" and kg.REPO.startswith("/tmp/")
    assert kg.OUT.startswith("/kaggle/working/")
    assert not kg.DATA_CACHE.startswith("/kaggle/working")
    assert kg.HEAD.startswith("/kaggle/working/")  # the head is an output


@pytest.mark.parametrize("rc", [1, 124])
def test_the_summary_carries_the_checks_own_exit_code(monkeypatch, tmp_path, rc):
    ran, emitted = _fake_kernel(monkeypatch, tmp_path, {"check": rc})
    assert kg.main() == 0
    assert emitted["summary"]["rc"] == {"tests": 0, "costs": 0, "dry": 0, "check": rc}
    assert emitted["check"]["rc"] == rc


STOPS = [
    ({"tests": 1}, None, "tests", ["tests"]),
    ({}, "1 failed, 39 passed in 9s", "tests", ["tests"]),
    ({"costs": 1}, None, "cost cell", ["tests", "costs"]),
    ({"costs": 124}, None, "cost cell", ["tests", "costs"]),
    ({"costs file": False}, None, "cost cell", ["tests", "costs"]),
    ({"dry": 1}, None, "dry", ["tests", "costs", "dry"]),
    ({"dry": 124}, None, "dry", ["tests", "costs", "dry"]),
]


@pytest.mark.parametrize("rcs,line,why,parts", STOPS)
def test_a_failed_part_stops_the_session_before_the_long_one(
    monkeypatch, tmp_path, rcs, line, why, parts
):
    ran, emitted = _fake_kernel(monkeypatch, tmp_path, rcs, *([line] if line else []))
    with pytest.raises(SystemExit, match=why):
        kg.main()
    assert [p for p, _, _ in ran][5:] == parts
    summary = emitted["summary"]
    assert why in summary["stopped"] and "check" not in summary["rc"]
    assert list(summary["rc"]) == parts
    for p in parts:
        assert summary["rc"][p] == rcs.get(p, 0)


@pytest.mark.parametrize(
    "word", ["pip install", "git clone", "git checkout", "uv sync"]
)
def test_a_failed_setup_stops_before_the_tests(monkeypatch, tmp_path, word):
    ran, emitted = _fake_kernel(monkeypatch, tmp_path, {word: 1})
    with pytest.raises(SystemExit, match="setup failed"):
        kg.main()
    assert "tests" not in [p for p, _, _ in ran] and "summary" not in emitted
    assert sum(v for k, v in emitted["setup"].items() if k.startswith("rc_")) == 1


def test_sh_kills_the_whole_group_at_its_cap(tmp_path):
    mark = tmp_path / "pid"
    t0 = time.time()
    rc = kg.sh(f"sleep 60 & echo $! > {mark}; wait", 1.0, cwd=str(tmp_path))
    assert rc == 124 and time.time() - t0 < 20
    sleeper = int(mark.read_text())
    for _ in range(100):
        try:
            os.kill(sleeper, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        os.kill(sleeper, 9)
        raise AssertionError("the capped command's child outlived the cap")
    # the exit code is the command's, with a log too (pipefail under tee)
    log = tmp_path / "x.log"
    assert kg.sh("echo hi; exit 3", 30, cwd=str(tmp_path), log=str(log)) == 3
    assert log.read_text() == "hi\n"
    assert kg.sh("true", 30, cwd=str(tmp_path)) == 0
    monkey = dict(os.environ)
    assert (
        kg.sh('test "$EAGLE_X" = 7', 30, cwd=str(tmp_path), env={"EAGLE_X": "7"}) == 0
    )
    assert os.environ == monkey


def test_costs_ok_needs_every_cell():
    costs = session()["costs"]
    assert kg.costs_ok(costs)
    for path in (
        ("head_step_ms",),
        ("plain_step_ms",),
        ("plain_step_table_ms",),
        ("plain_step_table_again_ms",),
        ("verify_table_ms", "7"),
    ):
        d = copy.deepcopy(costs)
        _set(d, path, KeyError)
        assert not kg.costs_ok(d), path
        # and the scorer voids the same file
        assert ss.costs_of(d) is None, path
    d = copy.deepcopy(costs)
    d["plain_step_table_ms"] = {"n": 30}
    assert not kg.costs_ok(d)
    assert not kg.costs_ok({"missing": "x", "error": "y"})
    # whatever the wrapper lets through, the scorer can read
    assert ss.costs_of(costs) is not None


def test_the_wrappers_compact_results():
    d = session()
    c = kg.costs_result(d["costs"])
    assert c["plain_step_ms"] == 15.8 and c["head_step_ms"] == 1.7
    assert c["verify_table_ms"]["7"] == 16.7 and c["git"] == PIN[:7]
    assert c["errors"] == {}
    bad = {"head_step_ms_error": "RuntimeError: x", "environment": {}}
    assert kg.costs_result(bad)["errors"] == {"head_step_ms_error": "RuntimeError: x"}
    assert kg.costs_result({})["plain_step_ms"] is None
    res = d["result"]
    res["train"]["log"] = [{"loss": 2.0, "top1": 0.1}, {"loss": 1.0, "top1": 0.5}]
    res["train"]["curve"] = [{"step": 10, "s": 300.0, "tokens_per_round": {"a": 2.0}}]
    r = kg.check_result(res)
    assert r["last"]["loss"] == 1.0 and r["curve"] == [[10, 300.0, {"a": 2.0}]]
    assert r["tokens_per_round"]["held_code"]["2"] == 2.0
    assert kg.check_result({})["tokens_per_round"] == {}
    assert kg.check_result({"missing": "p", "error": "e"})["missing"] == "e"


def test_tests_result_needs_the_cuda_test_to_run():
    ok = kg.tests_result(0, ["....", "40 passed in 3.2s"])
    assert ok["ok"] and not ok["cuda_skipped"]
    skip = kg.tests_result(
        0,
        [
            "SKIPPED [1] tests/test_spec_draft_graph.py:200: needs CUDA",
            "39 passed, 1 skipped",
        ],
    )
    assert skip["cuda_skipped"] and not skip["ok"]
    assert not kg.tests_result(1, ["1 failed, 39 passed"])["ok"]
    assert not kg.tests_result(2, ["40 passed in 3.2s"])["ok"]  # the code counts
    assert not kg.tests_result(0, ["1 error, 40 passed"])["ok"]
    assert not kg.tests_result(0, [])["ok"]


def test_gpu_samples_reads_the_csv(tmp_path):
    p = tmp_path / "g.csv"
    p.write_text(
        "timestamp, clocks.sm, power, temp, util, reasons\n"
        "t, 1590 MHz, 70.0 W, 60, 99 %, 0x0000000000000000\n"
        "t, 1500 MHz, 68.0 W, 61, 99 %, 0x0000000000000004\n"
        "broken\n"
    )
    g = kg.gpu_samples(str(p))
    assert g["n"] == 2 and g["sm_mhz_min"] == 1500.0 and g["power_w_mean"] == 69.0
    assert len(g["throttle_reasons"]) == 2
    assert kg.gpu_samples(str(tmp_path / "none.csv")) == {"n": 0}


# ------------------------------------------------------------ the doc

DOC = (ROOT / "docs/spec_eagle_check_t4.md").read_text()


def _flat(text):
    return re.sub(r"\s+", " ", text)


def test_the_doc_states_the_scorers_bands_and_go_line():
    doc = _flat(DOC)
    for lo, hi, phrase in (
        (*ss.PLAIN_BAND, "{:.1f} to {:.1f} ms"),
        (*ss.TABLE_BAND, "takes {:.1f} to {:.1f} ms off"),
        (*ss.HEAD_BAND, "takes {:.1f} to {:.1f} ms"),
        (*ss.TOKENS_BAND, "yields {:.1f} to {:.1f} tokens"),
    ):
        assert phrase.format(lo, hi) in doc, phrase
    assert f"is {ss.SPEEDUP_BAND[0]}x to {ss.SPEEDUP_BAND[1]}x" in doc
    # the doc prints one decimal: the constants are those numbers exactly
    assert ss.PLAIN_BAND == (15.0, 16.6) and ss.TABLE_BAND == (0.6, 1.8)
    assert ss.HEAD_BAND == (1.2, 2.6) and ss.TOKENS_BAND == (1.8, 3.4)
    assert ss.SPEEDUP_BAND == (1.2, 2.0) and ss.GO == 1.65 and ss.TF_AGREE == 0.99
    assert f"at least {ss.GO}x" in doc and f"below {ss.GO}x" in doc.lower()
    assert f"at least {ss.TF_AGREE:.0%}" in doc
    assert "(head step + 0.05)" in doc and ss.FUSE_MS == ss.ROUND_MS == 0.05
    assert "draft lengths 2 to 6" in doc and ss.KS == (2, 3, 4, 5, 6)
    assert "Predicted: no-go, at about 1.5x" in doc
    assert "`model_vs_plain_without_table`" in doc
    assert "model_vs_plain_without_table" in ss.score(session(), PIN)


def test_the_docs_go_line_arithmetic():
    """1.65 is halfway from the current drafter against the table-on plain
    step to the figure the model must show."""
    d = json.loads((ROOT / "results/spec_compile_t4/summary.json").read_text())
    row = d["row"]["code_vs_compiled_graphed_plain"]
    assert round(row, 2) == 1.53
    current = round(1.53 * 14.7 / 15.74, 2)
    need = round(ss.TARGET * ss.MODEL_HIGH, 2)
    assert (current, need) == (1.43, 1.87)
    assert ss.GO == pytest.approx((current + need) / 2)
    doc = _flat(DOC)
    for text in ("about 1.43x", "show 1.87x", "1.53x scaled by 14.7 over 15.74"):
        assert text in doc
    assert "the 4% the model can be off" in doc and ss.MODEL_HIGH == 1.04
    # the bar against today's plain step, beside the 1.53x row's
    assert round(15.74 / 14.7 - 1, 2) == 0.07
    assert "about 7% harder" in doc and "(15.74 ms over about 14.7)" in doc
    gemv = _flat((ROOT / "docs/gemv_c1.md").read_text())
    assert "| −1.07 | −1.08 | yes |" in gemv and "took 1.07 ms off" in doc
    assert round(15.74 - 1.07, 1) == 14.7


def test_the_docs_figures_from_the_1_53x_session():
    g = json.loads(
        (ROOT / "results/spec_compile_t4/session/cc/summary.json").read_text()
    )["groups"]["code"]
    prof = json.loads(
        (
            ROOT / "results/spec_compile_t4/session/cc/spec_draft_profile.json"
        ).read_text()
    )
    doc = _flat(DOC)
    assert round(g["survival"]["s"][0], 2) == 0.92 and "0.92 of first drafts" in doc
    assert round(g["fixed"]["4"]["tokens_per_round"], 2) == 4.14
    assert "4.14 tokens a round at a fixed length of 4" in doc
    assert round(prof["costs"]["draft_step_ms"]["median"], 2) == 6.08
    assert "6.08 ms a drafted token" in doc
    errs = [abs(e) for e in g["model_error"].values()]
    assert round(max(errs), 3) == 0.036 and "within 3.6%" in doc
    d = json.loads((ROOT / "results/spec_compile_t4/summary.json").read_text())
    step = d["report"]["parts"]["cc"]["groups"]["code"]["gplain_step_ms"]
    assert f"{step:.2f} ms on code" in doc


def test_the_docs_session_is_the_wrappers():
    doc = _flat(DOC)
    a = sc.parse_args(kg.CHECK_ARGS.split() + ["--out", "x"])
    total = a.train_code + a.train_sql + a.train_prose
    assert f"{total:,} prompts" in doc and f"{total:,} training sequences" in doc
    assert f"{a.train_code:,} from CodeAlpaca-20k" in doc
    assert f"{a.train_sql:,} from sql-create-context" in doc
    assert f"{a.train_prose:,} from databricks-dolly-15k" in doc
    assert f"for {a.train_seconds / 60:.0f} minutes" in doc
    assert f"{a.train_seconds / 60:.0f} minutes of training" in doc
    assert f"{a.held} held-out prompts" in doc and "128 tokens" in doc
    assert "(2e-4)" in doc and a.lr == 2e-4
    assert (
        "30 repetitions a cell" in doc
        and "--reps 30" in (ROOT / "scripts/kaggle_spec_eagle.py").read_text()
    )
    assert f"caps add to {sum(kg.CAPS_S.values()) // 60} minutes" in doc
    dry = sc.parse_args(kg.DRY_ARGS.split() + ["--out", "x"])
    n = dry.train_code + dry.train_sql + dry.train_prose
    assert f"on {n} prompts with one minute of training" in doc
    assert dry.train_seconds == 60
    assert "381 tokens" in doc and 3 * (a.max_tokens - 1) == 381
    for _, repo, _, _ in sc.SOURCES:
        assert repo.split("/")[1] in doc


def test_the_vocabulary_cut_arithmetic_the_doc_and_readme_state():
    """A free LM head on the 0.5B drafter, acceptance unchanged: the 1.53x
    round scaled, against today's plain step."""
    doc = _flat(DOC)
    # the head's share of a 0.5B draft step, by weight bytes
    vocab, d_draft, params = 151_936, 896, 494_032_768
    share = vocab * d_draft / params
    assert round(share, 3) == 0.276
    assert round(share * 6.08, 1) == 1.7 and "at most about 1.7 ms" in doc
    steps = 30.7 / 6.08  # draft steps in the 48.4 ms code round
    got = [
        1.53 * 48.4 / (48.4 - steps * head_ms) * 14.7 / 15.74 for head_ms in (1.2, 1.7)
    ]
    assert 1.6 <= got[0] < got[1] <= 1.75 < ss.TARGET
    assert "models to 1.6x to 1.75x against the table-on plain step" in doc
    spec = _flat((ROOT / "docs/spec_compile_t4.md").read_text())
    assert "48.4 ms for 4.82 tokens, 30.7 of them drafting" in spec
    assert "took 48.4 ms for 4.82 tokens, and 30.7 ms of it was drafting" in doc
    readme = _flat((ROOT / "README.md").read_text())
    assert "cutting the draft model's output vocabulary" in readme
    assert "With that head free and acceptance unchanged, the round model" in readme
    assert "stays under the target against today's plain step" in readme
    assert "every draft still accepted" not in readme
    # with every draft accepted instead, the same arithmetic passes 2x: 7
    # tokens from 6 draft steps and a 7-row verify (the 1.53x session's cell)
    cells = json.loads((ROOT / "results/spec_compile_t4/summary.json").read_text())
    verify7 = cells["report"]["parts"]["cc"]["verify_ms"]["7"]
    assert round(verify7, 2) == 17.63
    full = [
        14.7 * 7 / (6 * (6.08 - head_ms) + verify7 + ss.ROUND_MS)
        for head_ms in (1.2, 1.7)
    ]
    assert 2.0 < full[0] < full[1] and full[0] > ss.TARGET
    assert "With every draft accepted the same arithmetic gives more than 2x" in doc
    assert "keeps the 1.53x session's acceptance (4.82 tokens a round)" in doc
    assert "(docs/spec_eagle_check_t4.md)" in readme


# ------------------------------------------------------------ after the scorer pass

# the prediction as first pushed (a69a0080): a byte prefix of the doc from then on
PUSHED_BYTES = 7486
PUSHED_SHA256 = "9c27b40ed8ff11bc23cab128ba309681960b70e3700c86058f35a4defcfdcdc5"


def test_the_pushed_prediction_is_a_byte_prefix_of_the_doc():
    import hashlib

    raw = (ROOT / "docs/spec_eagle_check_t4.md").read_bytes()
    assert hashlib.sha256(raw[:PUSHED_BYTES]).hexdigest() == PUSHED_SHA256
    rest = raw[PUSHED_BYTES:].decode()
    assert rest.startswith("\n## Addendum (2026-12-24, before the pin)\n")


def test_the_addendum_states_what_the_scorer_now_checks():
    doc = _flat(DOC)
    add = doc.split("## Addendum (2026-12-24, before the pin)")[1]
    t = ss.TRAIN_PROMPTS
    assert (
        f"{t['code']:,}, {t['sql']:,} and {t['prose']:,} training prompts, "
        f"{ss.TRAIN_SECONDS:,} seconds of training (95% of it counts), "
        f"{ss.MAX_TOKENS} tokens a sequence, {ss.REPS} repetitions a cell, "
        f"{ss.SCORED_PROMPTS} scored prompts" in add
    )
    tokens = ss.SCORED_PROMPTS * (ss.MAX_TOKENS - 1)
    assert tokens == 381
    assert f"At each of {min(ss.KS)} to {max(ss.KS)}" in add
    assert f"must hold {tokens} tokens" in add
    assert f"between {tokens} / (k + 1) and {tokens}" in add
    assert f"the two medians agree within {ss.BASELINE_AGREE:.0%}" in add
    assert "The scored figure is still the first cell's." in add
    # a baseline cell 10% slow lifts the predicted 1.5x to the go line
    assert round(1.5 * 1.10, 2) == ss.GO
    assert "ran 10% slow, a 1.5x head would read 1.65x" in add
    assert "item 1 needs the count to be 0" in add
    from bench.spec_draft_study import PROMPTS

    assert sum(len(v) for v in PROMPTS.values()) == 9
    assert "against all nine scored prompts" in add
    # the same-task prompt the filter keeps
    kept = "Implement a stack data structure in Python with push and pop."
    assert f'"{kept}"' in add
    flat = [p for ps in PROMPTS.values() for p in ps]
    assert sc.count_near([kept], flat) == 0
    assert any("class for a stack" in p for p in PROMPTS["code"])
    assert "shares half of a scored prompt's words of five letters or more" in add
    assert sc.WORD.pattern == "[a-z]{5,}"
    assert "download under /tmp" in add and kg.DATA_CACHE.startswith("/tmp/")
    caps = sum(kg.CAPS_S.values())
    assert f"caps add to {caps // 60} minutes" in add and caps == 8400
    # setup's own caps: nvidia-smi, uv, the clone, the checkout, the sync
    assert (60 + 300 + 300 + 60 + 900) / 60 == 27
    assert "after up to 27 minutes of setup" in add
    src = (ROOT / "scripts/kaggle_spec_eagle.py").read_text()
    for cap in (
        'sh("nvidia-smi", 60,',
        '-m pip install -q uv", 300,',
        '{SHA} && git log --oneline -1", 60)',
        'sh("uv sync -q --python 3.12", 900)',
    ):
        assert cap in src, cap
    assert "Each point below makes item 1 harder to pass" in add
