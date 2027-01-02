"""D-P-1 (docs/rl_dp1_t4.md): the scorer, bench/rl_dp1_summary.py, on a real
committed record (session 2's three seeds, results/rl_s2_t4) and on that
record changed one field at a time; the kernel, scripts/kaggle_rl_dp1.py,
runs what the prediction states and the scorer checks."""

from __future__ import annotations

import copy
import json
import math
import pathlib
import shutil
import types

import pytest

from bench import rl_dp1_summary as s

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/rl_dp1_t4.md"
S2 = ROOT / "results/rl_s2_t4"
SHA = "c" * 40
PUSHED_SHA256 = "221ecc9de016ddf220c1ae10066cd90551dc7efc52248687eded8de78ac8f16a"


def _real() -> list[dict]:
    return [s.load_dir(str(S2 / f"seed{i}")) for i in s.SEEDS]


def _as_dp1(runs: list[dict], sampled_shift: float = -0.05) -> list[dict]:
    """Session 2's record made into what a D-P-1 session writes: its config
    switched to the D-P-1 arguments, one commit, and step-100 sampled
    evaluations made from its greedy ones (each problem's score flipped
    to 0 for the first share of correct ones)."""
    out = copy.deepcopy(runs)
    for r in out:
        r["setup"]["sha"] = r["setup"]["sha_pinned"] = SHA
        r["config"]["args"].update(s.CONFIG)
        extra = []
        for e in r["evals"]:
            # rl.run records each evaluation's settings since D-P-1
            e["temperature"], e["top_p"] = s.GREEDY
            if e["step"] == 100:
                c = list(e["correct"])
                drop = round(-sampled_shift * len(c))
                for i in [i for i, x in enumerate(c) if x][:drop]:
                    c[i] = 0
                extra.append(
                    {**e, "set": f"{e['set']}_sampled", "correct": c,
                     "accuracy": sum(c) / len(c), "temperature": 1.0,
                     "top_p": 0.95}
                )  # fmt: skip
        r["evals"] += extra
    return out


def test_session_2s_record_is_not_measured():
    out = s.score(_real())
    assert out["verdict"] == "not measured"
    # it trained on GSM8K with the boxed prompt and sampled nothing
    assert not any(x["config_ok"] for x in out["seeds"])
    assert out["means"]["100/gsm8k_sampled"] is None
    assert not out["items"]["3"] and not out["items"]["4"] and not out["items"]["8"]
    # the greedy figures are the committed ones, pooled over the three seeds
    accs = [
        s._eval(r["evals"], 100, "gsm8k")["accuracy"] for r in _real()
    ]  # train.result.json's figures, read independently below
    res = [json.loads((S2 / f"seed{i}/train.result.json").read_text()) for i in s.SEEDS]
    from_result = [
        next(
            e["accuracy"] for e in x["evals"] if (e["step"], e["set"]) == (100, "gsm8k")
        )
        for x in res
    ]
    assert accs == from_result
    assert out["means"]["100/gsm8k"]["mean"] == pytest.approx(sum(from_result) / 3)
    assert round(out["means"]["100/math500"]["mean"], 4) == 0.2533
    assert round(out["means"]["0/gsm8k"]["mean"], 3) == 0.381
    assert out["means"]["0/math500"]["ci95"] == [0.136, 0.2]
    assert out["items"]["1"] and out["items"]["2"] and out["items"]["5"]
    assert out["items"]["6"] and out["items"]["7"]
    assert out["paper_base_inside_ci"] == {"gsm8k": True, "math500": True}


def test_the_pooled_mean_is_the_mean_of_the_three_accuracies():
    runs = _real()
    for step, name in [(0, "gsm8k"), (100, "gsm8k"), (100, "math500")]:
        accs = [s._eval(r["evals"], step, name)["accuracy"] for r in runs]
        p = s.pooled(runs, step, name)
        assert p["mean"] == pytest.approx(sum(accs) / 3)
        assert p["ci95"][0] < p["mean"] < p["ci95"][1]
        assert p["n"] == (1319 if name == "gsm8k" else 500)


def test_a_complete_session_short_of_the_paper():
    out = s.score(_as_dp1(_real()))
    assert out["items"]["8"], [x["complete"] for x in out["seeds"]]
    assert (
        out["verdict"]
        == s.VERDICTS["short"]
        == "short of SimpleRL-Zoo's Qwen2.5-0.5B row"
    )
    g = out["means"]["100/gsm8k_sampled"]["mean"]
    assert g == pytest.approx(out["means"]["100/gsm8k"]["mean"] - 0.05, abs=0.001)
    assert out["gap_to_paper"]["gsm8k"] == pytest.approx(0.495 - g)
    assert out["items"]["3"] and out["items"]["4"]
    assert out["items_held"] == 8


def test_replicated_needs_both_sampled_means_at_or_above_the_paper():
    runs = _as_dp1(_real(), sampled_shift=0.0)
    # GSM8K's 0.529 is above 0.495; MATH-500's 0.253 is not
    assert s.score(runs)["verdict"] == s.VERDICTS["short"]
    for r in runs:
        for e in r["evals"]:
            if e["set"] == "math500_sampled":
                e["correct"] = [1] * 172 + [0] * 328  # 0.344
    assert s.score(runs)["verdict"] == s.VERDICTS["replicated"]
    for e in runs[2]["evals"]:
        if e["set"] == "math500_sampled":
            e["correct"] = [1] * 171 + [0] * 329
    assert s.score(runs)["verdict"] == s.VERDICTS["short"]


@pytest.mark.parametrize(
    ("key", "value"),
    [("train_set", "gsm8k"), ("prompt", "boxed"), ("sample_top_p", 1.0),
     ("sample_temperature", 0.6), ("max_tokens", 1024), ("steps", 50),
     ("lr", 1e-6), ("layers", 2), ("eval_limit", 16), ("reward", "format")],
)  # fmt: skip
def test_any_other_argument_is_not_measured(key, value):
    runs = _as_dp1(_real())
    runs[1]["config"]["args"][key] = value
    out = s.score(runs)
    assert not out["seeds"][1]["config_ok"] and not out["items"]["8"]
    assert out["verdict"] == "not measured"


@pytest.mark.parametrize(
    "change",
    ["dirty", "sha", "tests", "rc", "step", "eval", "seed", "commit"],
)
def test_an_incomplete_session_is_not_measured(change):
    runs = _as_dp1(_real())
    r = runs[0]
    if change == "dirty":
        r["setup"]["dirty"] = " M rl/run.py"
    elif change == "sha":
        r["setup"]["sha"] = "d" * 40
    elif change == "tests":
        r["tests"]["ok"] = False
    elif change == "rc":
        r["train"]["rc"] = 124
    elif change == "step":
        r["steps"] = r["steps"][:99]
    elif change == "eval":
        r["evals"] = [e for e in r["evals"] if e["set"] != "math500_sampled"]
    elif change == "seed":
        r["train"]["seed"] = 1
    elif change == "commit":
        r["setup"]["sha"] = r["setup"]["sha_pinned"] = "e" * 40
    assert s.score(runs)["verdict"] == "not measured"


@pytest.mark.parametrize(
    ("acc", "held"),
    [(0.40, True), (0.54, True), (0.3999, False), (0.5401, False)],
)
def test_item_1_band_edges(acc, held):
    assert s._within(acc, s.BANDS["gsm8k"]) is held


def test_the_bands_are_the_docs():
    doc = " ".join(DOC.read_text().split())
    assert s.BANDS == {
        "gsm8k": (0.40, 0.54),
        "math500": (0.22, 0.33),
        "gsm8k_sampled": (0.33, 0.50),
        "math500_sampled": (0.18, 0.31),
    }
    assert s.BASE_BANDS == {"gsm8k": (0.30, 0.42), "math500": (0.09, 0.19)}
    for text in (
        "**GSM8K, greedy, step 100:** within [0.40, 0.54]",
        "**MATH-500, greedy, step 100:** within [0.22, 0.33]",
        "**GSM8K, sampled, step 100:** within [0.33, 0.50]",
        "**MATH-500, sampled, step 100:** within [0.18, 0.31]",
        "GSM8K within [0.30, 0.42] and MATH-500 within [0.09, 0.19]",
        "GSM8K at or above 0.495 and MATH-500 at or above 0.344",
        '**Predicted verdict: "short of SimpleRL-Zoo\'s Qwen2.5-0.5B row."**',
        "GSM8K 36.7 → 49.5 and MATH-500 15.8 → 34.4",
    ):
        assert text in doc, text
    assert s.PAPER == {"gsm8k": (0.367, 0.495), "math500": (0.158, 0.344)}
    # the predicted verdict follows from the bands: MATH-500's ends below
    assert s.BANDS["math500_sampled"][1] < s.PAPER["math500"][1]


def test_the_session_2_figures_the_doc_quotes():
    doc = " ".join(DOC.read_text().split())
    steps = [
        [
            json.loads(x)
            for x in (S2 / f"seed{i}/train/steps.jsonl").read_text().splitlines()
        ]
        for i in s.SEEDS
    ]
    rows = [r for st in steps for r in st]

    def mean(k):
        return round(sum(r[k] for r in rows) / len(rows))

    assert len(rows) == 300
    assert (mean("rollout_s"), mean("train_s"), mean("step_s")) == (29, 40, 69)
    assert mean("completion_len_mean") == 242
    out = s.score(_real())
    m5 = [
        e["mean_len"] for i in s.SEEDS for e in s.load_dir(str(S2 / f"seed{i}"))["evals"]
        if e["set"] == "math500"
    ]  # fmt: skip
    assert (round(min(m5)), round(max(m5))) == (356, 420)  # as first pushed
    # the correction: a range rounded outward
    assert (math.floor(min(m5)), math.ceil(max(m5))) == (355, 421)
    assert (round(min(m5), 1), round(max(m5), 1)) == (355.8, 420.4)
    g100 = sorted(x["accuracy"]["100/gsm8k"] for x in out["seeds"])
    m100 = sorted(x["accuracy"]["100/math500"] for x in out["seeds"])
    assert [round(x, 3) for x in (g100[0], g100[-1], m100[0], m100[-1])] == [
        0.519, 0.540, 0.248, 0.260,
    ]  # fmt: skip
    setup = [
        json.loads((S2 / f"seed{i}/train.result.json").read_text()) for i in s.SEEDS
    ]
    pre = [round(x["minutes"] - x["part_minutes"], 1) for x in setup]
    assert (min(pre), max(pre)) == (1.5, 1.9)
    for text in (
        "averaged 29 s of rollout and 40 s of training (69 s in all) at 242 tokens",
        "averaged 356 to 420 tokens",
        "ran 355.8 to 420.4 tokens: 355 to 421, not 356 to 420",
        "reached 0.519 to 0.540",
        "reached 0.248 to 0.260",
        "base model scored 0.381 and 0.168",
        "session 2's took 1.5 to 1.9 min with the tests",
    ):
        assert text in doc, text


def test_load_dir_reads_a_session_output(tmp_path):
    shutil.copytree(S2 / "seed1", tmp_path / "seed1")
    run = s.load_dir(str(tmp_path / "seed1"))
    assert len(run["steps"]) == 100 and run["config"]["args"]["seed"] == 1
    (tmp_path / "seed1/train/config.json").unlink()
    run = s.load_dir(str(tmp_path / "seed1"))
    assert run["config"] is None and not s.seed_report(run)["config_ok"]


def test_main_writes_the_summary(tmp_path, capsys):
    out = tmp_path / "summary.json"
    assert s.main([str(S2 / f"seed{i}") for i in s.SEEDS] + ["--out", str(out)]) == 0
    assert json.loads(out.read_text())["verdict"] == "not measured"


# the kernel


def test_the_kernel_trains_the_predicted_run(monkeypatch):
    from rl import run
    from scripts import kaggle_rl_dp1 as k

    monkeypatch.setattr(k, "SEED", "2")
    common = k.COMMON.format(model="/m")
    got = {}
    monkeypatch.setattr(run, "cmd_train", lambda a: got.setdefault("a", a) and 0)
    run.main(k.train_args("/o/train", common).split())
    a = vars(got["a"])
    # what the scorer requires of train/config.json, and the rest of the run
    assert {key: a[key] for key in s.CONFIG} == s.CONFIG | {"lr": 3e-06}
    assert (a["seed"], a["math500"], a["eval_at"], a["sampled_at"]) == (
        2,
        True,
        "0,100",
        "100",
    )
    assert (a["temperature"], a["train_device"], a["roll_device"]) == (
        1.0,
        "cuda:0",
        "cuda:1",
    )
    assert a["deadline_s"] == k.DEADLINE_S == 11700
    assert k.MODEL_ID == "Qwen/Qwen2.5-0.5B"
    assert k.REVISION == "060db6499f32faf8b98477b0a26969ef7d8b9987"
    assert k.STEPS == s.STEPS == 100


def test_the_kernel_evaluates_what_the_scorer_reads(monkeypatch):
    from scripts import kaggle_rl_dp1 as k

    want = {(step, n) for step, n in s.EVALS}
    greedy = {int(x) for x in k.EVAL_AT.split(",")}
    sampled = {int(x) for x in k.SAMPLED_AT.split(",")}
    got = {(st, n) for st in greedy for n in s.SETS}
    got |= {(st, f"{n}_sampled") for st in sampled for n in s.SETS}
    assert got == want  # nothing unread is run, nothing read is missing


def test_the_dry_part_is_short_and_on_a_small_model(monkeypatch):
    from rl import run
    from scripts import kaggle_rl_dp1 as k

    monkeypatch.setattr(k, "SEED", "0")
    got = {}
    monkeypatch.setattr(run, "cmd_train", lambda a: got.setdefault("a", a) and 0)
    run.main(k.dry_args("/o/dry", k.COMMON.format(model="/m")).split())
    a = vars(got["a"])
    assert (a["steps"], a["layers"], a["eval_limit"]) == (2, 2, 16)
    assert (a["max_tokens"], a["eval_tokens"], a["deadline_s"]) == (64, 64, 300)
    assert (a["eval_at"], a["sampled_at"]) == ("0,2", "2")
    assert (a["train_set"], a["prompt"], a["sample_top_p"]) == (
        "math_l14",
        "simple",
        0.95,
    )


def test_the_kernel_budget_is_the_docs():
    from scripts import kaggle_rl_dp1 as k

    assert k.CAPS_S == {"tests": 960, "dry": 600, "train": 12600}
    assert k.SESSION_S == k.SETUP_S + sum(k.CAPS_S.values()) == 14880
    assert k.CAPS_S["train"] - k.DEADLINE_S == 15 * 60
    assert k.deadline_for(k.CAPS_S["train"]) == k.DEADLINE_S
    assert k.deadline_for(12000) == 11100
    assert "(cap 210 min)" in k.__doc__ and k.CAPS_S["train"] == 210 * 60
    doc = " ".join(DOC.read_text().split())
    assert f"capped at {k.SESSION_S / 3600:.1f} h ({k.SESSION_S:,} s)" in doc
    assert f"{k.DEADLINE_S / 3600:.2f} h ({k.DEADLINE_S:,} s)" in doc
    assert f"at most {3 * k.SESSION_S / 3600:.1f} h of a week's 15 h" in doc
    assert "setup 20 min, tests 8 min, the dry part 10 min and training 210 min" in doc
    # the third pin moved 8 min from setup to the tests; the sum is the same
    assert k.SETUP_S == 12 * 60 and k.CAPS_S["tests"] == 16 * 60
    assert "the tests' cap goes from 8 to 16 min, and setup's from 20 to 12" in doc
    assert "(cap 16 min)" in k.__doc__
    used = [
        json.loads(p.read_text())["minutes"]
        for p in (ROOT / "results/rl_dp1_t4").glob("failed_v*/seed*/setup.result.json")
    ]
    assert len(used) == 3 and f"took at most {max(used)} min" in doc
    tests = json.loads(
        (ROOT / "results/rl_dp1_t4/failed_v2/seed0/tests.result.json").read_text()
    )
    assert f"took {float(tests['last'].split(' in ')[1].split('s')[0]):.0f} s" in doc
    # the correction: the hard stop, rounded up as a cap
    assert k.HARD_S == k.SESSION_S + 60 == 14940
    assert (
        f"at {k.HARD_S:,} s, so a session can use up to {_up(k.HARD_S / 3600, 2)} h"
        in doc
    )
    assert f"at most {_up(3 * k.HARD_S / 3600, 1)} h of a week's 15 h" in doc
    assert "4.15 h" in doc and "12.5 h" in doc


def _up(x: float, places: int) -> str:
    q = 10**places
    return f"{math.ceil(round(x * q, 9)) / q:.{places}f}"


def test_the_kernel_reads_the_math_split_and_tests_this_session():
    from scripts import kaggle_rl_dp1 as k

    src = (ROOT / "scripts/kaggle_rl_dp1.py").read_text()
    assert "len(data.math_l14())" in src
    assert k.PYARROW == "pyarrow==27.0.0" and "rc_pyarrow" in src
    assert (
        "tests/test_rl_dp1_t4.py" in k.TESTS and "tests/test_rl_dp1_run.py" in k.TESTS
    )
    assert k.BUNDLE.endswith("nanoserve_rl_dp1.tar.gz")


def test_the_kernel_refuses_a_seed_outside_the_three(monkeypatch):
    from scripts import kaggle_rl_dp1 as k

    monkeypatch.setattr(k, "SHA", "b" * 40)
    monkeypatch.setattr(k, "SEED", "3")
    with pytest.raises(SystemExit, match="SEED must be 0, 1 or 2"):
        k.main()


def test_the_pins_the_doc_states():
    from rl import data, tasks

    doc = " ".join(DOC.read_text().split())
    repo, name, rev = data.MATH_L14
    assert f"`{name}` in {repo} at revision {rev}" in doc
    assert f"{data.MATH_L14_N:,} problems" in doc
    assert "Question:\\n{question}\\nAnswer:\\nLet's think step by step.\\n" in doc
    assert (
        tasks.SIMPLE_TEMPLATE
        == "Question:\n{question}\nAnswer:\nLet's think step by step.\n"
    )


# survivors of the first read, each pinned by a field changed on its own


def _step0_ci(runs, seed, ci):
    for e in runs[seed]["evals"]:
        if (e["step"], e["set"]) == (0, "math500"):
            e["ci95"] = list(ci)


def _set_acc(runs, seed, step, name, k):
    for e in runs[seed]["evals"]:
        if (e["step"], e["set"]) == (step, name):
            e["correct"] = [1] * k + [0] * (e["n"] - k)
            e["accuracy"] = k / e["n"]


def test_item_5_needs_step_100_strictly_above_the_step_0_interval():
    runs = _as_dp1(_real())
    acc = s._eval(runs[1]["evals"], 100, "math500")["accuracy"]
    _step0_ci(runs, 1, (acc - 0.05, acc))  # equal to the high end: not above
    out = s.score(runs)
    assert not out["seeds"][1]["improved"] and not out["items"]["5"]
    _step0_ci(runs, 1, (acc - 0.05, acc + 0.01))  # inside the interval
    assert not s.score(runs)["items"]["5"]
    _step0_ci(runs, 1, (acc - 0.05, acc - 0.002))
    out = s.score(runs)
    assert out["seeds"][1]["improved"] and out["items"]["5"]
    # one seed short fails the item, though the other two improved
    _step0_ci(runs, 2, (0.1, 0.9))
    out = s.score(runs)
    assert [x["improved"] for x in out["seeds"]] == [True, True, False]
    assert not out["items"]["5"]


def test_item_6_needs_both_sets_in_their_bands():
    runs = _as_dp1(_real())
    assert s.score(runs)["items"]["6"]
    for i in s.SEEDS:  # GSM8K's base mean 0.45, above its band; MATH-500's stays
        _set_acc(runs, i, 0, "gsm8k", 594)
    out = s.score(runs)
    assert _within_base(out, "math500") and not _within_base(out, "gsm8k")
    assert not out["items"]["6"]


def _within_base(out, name):
    return s._within(out["means"][f"0/{name}"]["mean"], s.BASE_BANDS[name])


@pytest.mark.parametrize(("share", "collapsed"), [(0.49, True), (0.51, False)])
def test_item_7_collapse_is_half_the_best_five_step_reward(share, collapsed):
    runs = _as_dp1(_real())
    st = runs[0]["steps"]
    for x in st:
        x["reward_mean"] = 0.2
    for x in st[10:15]:
        x["reward_mean"] = 1.0
    for x in st[90:100]:
        x["reward_mean"] = share
    out = s.score(runs)
    assert out["seeds"][0]["best5_reward"] == pytest.approx(1.0)
    assert out["seeds"][0]["collapsed"] is collapsed
    assert out["items"]["7"] is not collapsed


def test_item_8_needs_the_pinned_commit_and_the_three_seeds():
    runs = _as_dp1(_real())
    for r in runs:  # one commit everywhere, but not the one the kernel pinned
        r["setup"]["sha_pinned"] = "f" * 40
    out = s.score(runs)
    assert not any(x["complete"] for x in out["seeds"]) and not out["items"]["8"]
    runs = _as_dp1(_real())
    runs[2]["train"]["seed"] = 0  # seed 0 twice, seed 2 never
    out = s.score(runs)
    assert all(x["complete"] for x in out["seeds"])  # each session ran as planned
    assert not out["items"]["8"] and out["verdict"] == "not measured"


@pytest.mark.parametrize("change", ["n", "short", "temperature", "top_p", "greedy"])
def test_every_evaluation_scores_its_full_set_at_its_settings(change):
    runs = _as_dp1(_real())
    e = next(
        x for x in runs[0]["evals"] if (x["step"], x["set"]) == (100, "math500_sampled")
    )
    g = next(x for x in runs[0]["evals"] if (x["step"], x["set"]) == (0, "gsm8k"))
    if change == "n":
        e["n"] = 499
    elif change == "short":  # fewer problems everywhere: not the full set
        for r in runs:
            for x in r["evals"]:
                if x["set"] == "math500_sampled":
                    x["correct"] = x["correct"][:400]
                    x["n"] = 400
    elif change == "temperature":
        e["temperature"] = 0.0
    elif change == "top_p":
        e["top_p"] = 1.0
    elif change == "greedy":
        g["temperature"] = 1.0
    out = s.score(runs)
    assert not out["seeds"][0]["complete"] and not out["items"]["8"]
    assert out["verdict"] == "not measured"
    if change == "short":
        assert out["means"]["100/math500_sampled"] is None


def test_session_2s_record_is_still_scored_as_committed():
    # session 2 recorded no settings: its greedy means are pooled, it is
    # not complete, and its per-set sizes are the full ones
    out = s.score(_real())
    assert out["means"]["100/math500"]["n"] == s.N["math500"] == 500
    assert out["means"]["0/gsm8k"]["n"] == s.N["gsm8k"] == 1319
    assert not any(x["complete"] for x in out["seeds"])


def _dry(evals, rc=0, steps=2):
    return {"rc": rc, "steps": steps, "evals": sorted(list(e) for e in evals)}


def test_the_dry_part_must_write_its_six_evaluations_at_their_settings():
    from scripts import kaggle_rl_dp1 as k

    six = sorted(k.DRY_EVALS)
    assert six == [
        (0, "gsm8k", 0.0, 1.0), (0, "math500", 0.0, 1.0),
        (2, "gsm8k", 0.0, 1.0), (2, "gsm8k_sampled", 1.0, 0.95),
        (2, "math500", 0.0, 1.0), (2, "math500_sampled", 1.0, 0.95),
    ]  # fmt: skip
    assert k.dry_ok(_dry(six))
    assert not k.dry_ok(_dry(six, rc=1)) and not k.dry_ok(_dry(six, steps=1))
    # the sampled evaluation never ran (keyed on the wrong step)
    assert not k.dry_ok(_dry([e for e in six if "sampled" not in e[1]]))
    # sampled evaluations written under the greedy names
    renamed = [(st, n.removesuffix("_sampled"), t, p) for st, n, t, p in six]
    assert not k.dry_ok(_dry(renamed))
    # top-p not passed to the sampled evaluation
    flat = [(st, n, t, 1.0 if "sampled" in n else p) for st, n, t, p in six]
    assert not k.dry_ok(_dry(flat))
    # an evaluation that records no settings
    assert not k.dry_ok(_dry([(st, n, None, None) for st, n, *_ in six]))
    # the kernel stops the session on a failed dry part
    src = (ROOT / "scripts/kaggle_rl_dp1.py").read_text()
    assert "if not dry_ok(dres):" in src


def test_the_pushed_prediction_is_a_prefix_of_the_doc():
    import hashlib

    b = DOC.read_bytes()
    pushed = b[:6956]  # docs/rl_dp1_t4.md as pushed at 55727674
    assert hashlib.sha256(pushed).hexdigest() == PUSHED_SHA256
    assert b[6956:].startswith(b"\n## Corrections before the run (2026-12-30)\n")


def test_the_failed_sessions_are_what_the_doc_says():
    """Both stopped in the dry part, before the train part: nothing scored."""
    d = ROOT / "results/rl_dp1_t4/failed_v1"
    doc = " ".join(DOC.read_text().split())
    shas, mins = set(), []
    for i in (0, 1):
        r = {
            n: json.loads((d / f"seed{i}/{n}.result.json").read_text())
            for n in ("setup", "tests", "dry")
        }
        shas.add(r["setup"]["sha"])
        assert r["setup"]["seed"] == str(i) and r["tests"]["ok"]
        assert r["dry"]["rc"] == 1 and r["dry"]["steps"] == 0
        mins.append(r["dry"]["minutes"])
        assert {e[0] for e in r["dry"]["evals"]} == {0}
        assert "unscale_ but _scale is None" in (d / f"seed{i}/kernel.log").read_text()
        assert not (d / f"seed{i}/train.result.json").exists()
    assert len(shas) == 1 and f"at the old pin, commit {shas.pop()}" in doc
    assert f"stopped {mins[0]} and {mins[1]} min in, under 0.2 h together" in doc
    assert sum(mins) / 60 < 0.2


@pytest.mark.parametrize(
    "rc, last, stops",
    [
        (0, "170 passed in 300.00s", False),
        (1, "1 failed, 169 passed in 300.00s", True),
        (0, "169 passed, 1 skipped in 300.00s", True),  # the memory check
        (124, "tests/test_rl_train.py ....", True),  # the part's time cap
    ],
)
def test_the_kernel_trains_only_if_its_tests_passed(
    monkeypatch, tmp_path, rc, last, stops
):
    """The memory check lives in the tests, so their failure must end the
    session before the 3 h train part. Runs the kernel's main with every
    command faked."""
    from scripts import kaggle_rl_dp1 as k

    class Proc:
        returncode = 0

        def __init__(self, *a, **kw):
            pass

        def communicate(self, timeout=None):
            return f"/hf/snapshots/{k.REVISION}\n", None

        def terminate(self, timeout=None):
            pass

        kill = wait = terminate

    class Reached(Exception):
        pass

    def sh(cmd, cap_s=None, cwd=None, env=None, log=None):
        if cmd != k.TESTS:
            return 0
        pathlib.Path(log).write_text(f"collected\n{last}\n")
        return rc

    def run_part(name, *a, **kw):
        raise Reached(name)

    monkeypatch.setattr(k, "SHA", "b" * 40)
    monkeypatch.setattr(k, "SEED", "0")
    monkeypatch.setattr(k, "OUT", str(tmp_path))
    monkeypatch.setattr(k, "bundle", lambda *a: None)
    monkeypatch.setattr(k, "sh", sh)
    monkeypatch.setattr(k, "out", lambda *a, **kw: "1\n2\n3\nTesla T4\n2")
    monkeypatch.setattr(k, "run_part", run_part)
    monkeypatch.setattr(k.subprocess, "Popen", Proc)
    monkeypatch.setattr(
        k.threading, "Timer", lambda *a: types.SimpleNamespace(start=int)
    )
    monkeypatch.setattr(k.os, "environ", dict(k.os.environ))
    with pytest.raises(SystemExit if stops else Reached) as e:
        k.main()
    assert ("tests failed or skipped" in str(e.value)) is stops
    assert str(e.value) == "dry" or stops
    wrote = json.loads((tmp_path / "tests.result.json").read_text())
    assert wrote["ok"] is not stops and wrote["rc"] == rc


def test_the_session_that_ran_out_of_memory_is_what_the_doc_says():
    d = ROOT / "results/rl_dp1_t4/failed_v2/seed0"
    doc = " ".join(DOC.read_text().split())
    r = {
        n: json.loads((d / f"{n}.result.json").read_text())
        for n in ("setup", "tests", "dry", "train")
    }
    steps = [json.loads(x) for x in (d / "steps.jsonl").read_text().splitlines()]
    assert f"at the second pin, commit {r['setup']['sha']}" in doc
    assert r["tests"]["ok"] and r["dry"]["rc"] == 0 and r["train"]["rc"] == 1
    assert [x["step"] for x in steps] == list(range(15)) and r["train"]["steps"] == 15
    assert {e["step"] for e in r["train"]["evals"]} == {0}
    log = (d / "kernel.log").read_text()
    assert "torch.OutOfMemoryError: CUDA out of memory" in log and "GPU 0 has" in log
    assert (
        f"trained {len(steps)} steps, and stopped at step {len(steps)} with a CUDA "
        f"out-of-memory error on the trainer's GPU, {r['train']['minutes']} min in."
    ) in doc
    n = json.loads((ROOT / "results/rl_dp1_t4/prompt_lengths.json").read_text())
    top = {s: (max(v), v.index(max(v))) for s, v in n["longest_per_step"].items()}
    ours, gsm = n["math_l14"], n["gsm8k_train"]
    assert f"end at {gsm['max']} tokens. MATH's reach {ours['max']:,}," in doc
    assert f"and {ours['over_gsm8k_max']} of the {ours['n']:,} are longer" in doc
    drew = n["longest_per_step"]["0"][15]
    assert f"step 15 of seed 0 drew one of {drew} tokens." in doc
    assert top["0"][0] == top["1"][0]
    assert (
        f"The longest prompt is {top['0'][0]:,} tokens in seed 0 (step {top['0'][1]}) "
        f"and seed 1 (step {top['1'][1]}), and {top['2'][0]} in seed 2 (step "
        f"{top['2'][1]})."
    ) in doc
    assert 3 * 4.15 == pytest.approx(12.45) and "4.15 h cap, 12.45 h," in doc
    acc = {e["set"]: e["accuracy"] for e in r["train"]["evals"]}
    rew = [x["reward_mean"] for x in steps]
    assert (
        f"its step-0 evaluations ({acc['gsm8k']:.3f} on GSM8K, {acc['math500']:.3f} on "
        f"MATH-500) and the rewards of its {len(rew)} steps ({min(rew):.3f} to "
        f"{max(rew):.3f})"
    ) in doc


def test_the_scorer_reads_the_same_with_steps_that_train_nothing():
    """The doc's section on tied steps: they count, and no item sees them."""
    runs = _as_dp1(_real())
    groups = [x["groups_learning"] for r in runs for x in r["steps"]]
    assert len(groups) == 300 and min(groups) == 24
    assert all(x["rows_trained"] > 0 for r in runs for x in r["steps"])
    want = s.score(runs)
    for r in runs:
        for x in r["steps"][::7]:
            x.update(rows_trained=0, groups_learning=0, loss=0.0, grad_norm=0.0)
    assert s.score(runs) == want
    doc = " ".join(DOC.read_text().split())
    assert "had none in 300 steps; its lowest step had 24 of 64 groups" in doc
