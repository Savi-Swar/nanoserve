"""D-P-1 (docs/rl_dp1_t4.md): the scorer, bench/rl_dp1_summary.py, on a real
committed record (session 2's three seeds, results/rl_s2_t4) and on that
record changed one field at a time; the kernel, scripts/kaggle_rl_dp1.py,
runs what the prediction states and the scorer checks."""

from __future__ import annotations

import copy
import json
import pathlib
import shutil

import pytest

from bench import rl_dp1_summary as s

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/rl_dp1_t4.md"
S2 = ROOT / "results/rl_s2_t4"
SHA = "c" * 40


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
            if e["step"] == 100:
                c = list(e["correct"])
                drop = round(-sampled_shift * len(c))
                for i in [i for i, x in enumerate(c) if x][:drop]:
                    c[i] = 0
                extra.append(
                    {**e, "set": f"{e['set']}_sampled", "correct": c,
                     "accuracy": sum(c) / len(c)}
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
    assert (round(min(m5)), round(max(m5))) == (356, 420)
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

    assert k.CAPS_S == {"tests": 480, "dry": 600, "train": 12600}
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
    assert k.SETUP_S == 20 * 60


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
