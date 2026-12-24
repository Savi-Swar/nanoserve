"""RL session 2's scorer (bench/rl_s2_summary.py) on synthetic session
outputs: every item's edges, every verdict, and the kernel's settings
against the prediction (docs/rl_s2_t4.md)."""

from __future__ import annotations

import json
import pathlib

import pytest

from bench import rl_s2_summary as s

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/rl_s2_t4.md"
# the prediction as merged and pinned (PR 120, tag rl-s2-pin)
MERGED_BYTES = 6233
MERGED_SHA256 = "0ec3751cee15f7f8c790c0a1313856dd33d66491139f3e9fe89d87f2f2f6d0b1"
SHA = "a" * 40
GAP = {
    "tokens": 1000,
    "mean": -0.001,
    "abs_mean": 0.01,
    "max_abs": 0.5,
    "kl_k3": 0.0005,
    "ratio_max": 1.6,
    "outside_clip_frac": 0.002,
}


def _run(
    seed=0,
    acc0=0.38,
    ci_hi=0.406,
    acc100=0.52,
    math100=0.2,
    steps=100,
    tail_len=240.0,
    tail_reward=0.6,
    best_reward=0.65,
    gap=GAP,
    rc=0,
    tests_ok=True,
    dirty="",
    drop_eval=None,
):
    steps_l = []
    for i in range(steps):
        r = best_reward if 40 <= i < 45 else (tail_reward if i >= 90 else 0.5)
        steps_l.append(
            {
                "step": i,
                "reward_mean": r,
                "completion_len_mean": tail_len if i >= 90 else 200.0,
                "step_s": 90.0,
                "extra": {"backend": "main", "sampler_gap": gap},
            }
        )
    evals = []
    for st in s.EVAL_AT:
        for name in s.SETS:
            if drop_eval == (st, name):
                continue
            a = (
                {0: acc0, 100: acc100}.get(st, 0.45)
                if name == "gsm8k"
                else ({0: 0.17, 100: math100}.get(st, 0.18))
            )
            evals.append(
                {
                    "step": st,
                    "set": name,
                    "accuracy": a,
                    "ci95": [a - 0.025, ci_hi if st == 0 else a + 0.025],
                }
            )
    return {
        "setup": {"sha": SHA, "sha_pinned": SHA, "dirty": dirty, "seed": str(seed)},
        "tests": {"ok": tests_ok, "rc": 0 if tests_ok else 1},
        "train": {"rc": rc, "seed": seed},
        "steps": steps_l,
        "evals": evals,
    }


def _three(**kw):
    return [_run(seed=i, **kw) for i in s.SEEDS]


def test_a_clean_session_holds_every_item():
    out = s.score(_three())
    assert out["items"] == {str(i): True for i in range(1, 7)}
    assert out["verdict"] == "zero-RL improves GSM8K in our loop"
    assert out["gsm8k_step100_mean"] == pytest.approx(0.52)
    assert out["gsm8k_step100_spread"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("acc", "held"), [(0.45, True), (0.4499, False), (0.60, True), (0.6001, False)]
)
def test_item_1_band_edges(acc, held):
    out = s.score(_three(acc100=acc))
    assert out["items"]["1"] is held
    assert out["verdict"] == (
        "zero-RL improves GSM8K in our loop"
        if held
        else "zero-RL improves GSM8K, outside the predicted band"
    )


def test_item_1_reads_the_mean_over_seeds():
    runs = [
        _run(seed=0, acc100=0.47),
        _run(seed=1, acc100=0.43),
        _run(seed=2, acc100=0.46),
    ]
    out = s.score(runs)
    assert out["gsm8k_step100_mean"] == pytest.approx(0.4533333)
    assert out["items"]["1"] and out["gsm8k_step100_spread"] == pytest.approx(0.04)


def test_item_2_needs_every_seed_above_its_own_step0_interval():
    runs = _three()
    runs[1] = _run(seed=1, acc100=0.50, ci_hi=0.50)  # equal is not above
    out = s.score(runs)
    assert not out["items"]["2"] and out["verdict"] == "no reliable improvement"
    runs[1] = _run(seed=1, acc100=0.5001, ci_hi=0.50)
    assert s.score(runs)["items"]["2"]


@pytest.mark.parametrize(
    ("m", "held"), [(0.14, True), (0.1399, False), (0.30, True), (0.3001, False)]
)
def test_item_3_band_edges(m, held):
    assert s.score(_three(math100=m))["items"]["3"] is held


@pytest.mark.parametrize(
    ("change", "held"),
    [
        ({}, True),
        ({"abs_mean": 0.001}, True),
        ({"abs_mean": 0.0009}, False),  # a zero gap points at a bug
        ({"abs_mean": 0.05}, True),
        ({"abs_mean": 0.0501}, False),
        ({"kl_k3": 0.005}, True),
        ({"kl_k3": 0.0051}, False),
        ({"outside_clip_frac": 0.02}, True),
        ({"outside_clip_frac": 0.0201}, False),
    ],
)
def test_item_4_gap_edges(change, held):
    out = s.score(_three(gap={**GAP, **change}))
    assert out["items"]["4"] is held


def test_item_4_reads_the_median_over_every_logged_step():
    runs = _three()
    for st in runs[0]["steps"][:60]:  # 60 of 300 steps far out: the median holds
        st["extra"]["sampler_gap"] = {**GAP, "abs_mean": 0.9}
    out = s.score(runs)
    assert out["items"]["4"] and out["gap"]["abs_mean_median"] == pytest.approx(0.01)
    assert out["gap"]["steps"] == 300


def test_item_4_without_a_logged_gap_is_false():
    out = s.score(_three(gap=None))
    assert not out["items"]["4"] and out["gap"]["steps"] == 0


@pytest.mark.parametrize(
    ("kw", "held"),
    [
        ({}, True),
        ({"tail_len": 30.0}, True),
        ({"tail_len": 29.9}, False),
        ({"tail_reward": 0.325, "best_reward": 0.65}, True),
        ({"tail_reward": 0.3249, "best_reward": 0.65}, False),
        ({"steps": 95}, False),  # steps 90-99 not all recorded
    ],
)
def test_item_5_collapse_edges(kw, held):
    runs = _three()
    runs[2] = _run(seed=2, **kw)
    assert s.score(runs)["items"]["5"] is held


@pytest.mark.parametrize(
    "kw",
    [
        {"rc": 124},
        {"tests_ok": False},
        {"dirty": " M rl/train.py"},
        {"steps": 99},
        {"drop_eval": (50, "math500")},
    ],
)
def test_item_6_fails_on_any_incomplete_seed(kw):
    runs = _three()
    runs[0] = _run(seed=0, **kw)
    assert not s.score(runs)["items"]["6"]


def test_item_6_needs_the_pinned_commit():
    runs = _three()
    runs[1]["setup"]["sha"] = "c" * 40
    assert not s.score(runs)["items"]["6"]
    runs = _three()
    runs[2]["setup"] = {"dirty": ""}
    assert not s.score(runs)["items"]["6"]


def test_item_6_needs_seeds_0_1_and_2():
    runs = [_run(seed=0), _run(seed=1), _run(seed=1)]
    assert not s.score(runs)["items"]["6"]


@pytest.mark.parametrize(
    "runs",
    [
        [_run(seed=0), _run(seed=1)],
        [_run(seed=0), _run(seed=1), _run(seed=2, drop_eval=(100, "gsm8k"))],
    ],
)
def test_fewer_than_three_step_100_scores_is_not_measured(runs):
    out = s.score(runs)
    assert out["verdict"] == "not measured"
    assert out["gsm8k_step100_mean"] is None and out["math500_step100_mean"] is None
    assert out["gsm8k_step100_spread"] is None
    assert not any(out["items"][i] for i in "1236")


def test_load_dir_reads_a_session_output(tmp_path):
    r = _run(seed=1)
    (tmp_path / "train").mkdir()
    for name in ("setup", "tests", "train"):
        (tmp_path / f"{name}.result.json").write_text(json.dumps(r[name]))
    for name in ("steps", "evals"):
        (tmp_path / f"train/{name}.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in r[name])
        )
    assert s.load_dir(str(tmp_path)) == r
    empty = s.load_dir(str(tmp_path / "missing"))
    assert empty["steps"] == [] and empty["setup"] is None


def test_the_doc_states_the_scorers_bands():
    doc = " ".join(DOC.read_text().split())
    assert f"is within [{s.GSM8K_BAND[0]:.2f}, {s.GSM8K_BAND[1]:.2f}]" in doc
    assert f"step 100 is within [{s.MATH_BAND[0]:.2f}, {s.MATH_BAND[1]:.2f}]" in doc
    assert f"within [{s.GAP_ABS_BAND[0]}, {s.GAP_ABS_BAND[1]}] nats" in doc
    assert f"k3 KL is at most {s.GAP_K3_MAX}" in doc
    assert f"would touch is at most {s.GAP_CLIP_MAX}" in doc
    assert f"below {s.COLLAPSE_LEN} tokens" in doc
    assert "steps 0, 25, 50, 75 and 100" in doc
    assert s.SIMPLERL_ZOO == {"gsm8k": (0.367, 0.495), "math500": (0.158, 0.344)}
    assert "36.7 → 49.5" in doc


def test_the_kernel_runs_the_predicted_configuration():
    from scripts import kaggle_rl_s2 as k

    assert k.STEPS == s.STEPS == 100 and k.LR == "3e-6"
    assert k.EVAL_AT == ",".join(str(x) for x in s.EVAL_AT)
    assert k.MODEL_ID == "Qwen/Qwen2.5-0.5B"
    assert k.REVISION == "060db6499f32faf8b98477b0a26969ef7d8b9987"
    assert "--prompts 64 --group 8" in k.COMMON and "--max-tokens 512" in k.COMMON
    assert "--temperature 1.0" in k.COMMON
    assert k.SESSION_S == 15000 and k.DEADLINE_S == 13500
    assert k.DEADLINE_S < k.CAPS_S["train"] < k.SESSION_S
    assert "tests/test_rl_s2_t4.py" in k.TESTS
    assert "tests/test_sample_logprobs.py" in k.TESTS
    doc = " ".join(DOC.read_text().split())
    assert "100 GRPO steps at learning rate 3e-6" in doc
    assert "each session stops at 4.2 h; training stops itself after 3.75 h" in doc
    assert f"{k.SESSION_S / 3600:.1f} h" == "4.2 h"
    assert f"{k.DEADLINE_S / 3600:.2f} h" == "3.75 h"


def test_the_kernel_refuses_a_seed_outside_the_three(monkeypatch):
    from scripts import kaggle_rl_s2 as k

    monkeypatch.setattr(k, "SHA", "b" * 40)
    monkeypatch.setattr(k, "SEED", "3")
    with pytest.raises(SystemExit, match="SEED must be 0, 1 or 2"):
        k.main()


def test_the_session_1_figures_the_doc_quotes():
    s1 = ROOT / "results/rl_s1_t4/session"
    rows = [
        json.loads(x) for x in (s1 / "calib_3e-6/steps.jsonl").read_text().splitlines()
    ]
    lens = [r["completion_len_mean"] for r in rows]
    assert len(rows) == 30
    assert round(sum(r["step_s"] for r in rows) / 30, 1) == 65.4
    assert (round(lens[0]), round(min(lens)), lens.index(min(lens))) == (200, 140, 13)
    assert round(lens[29]) == 246
    assert round(rows[0]["reward_mean"], 2) == 0.17
    assert round(sum(r["reward_mean"] for r in rows[20:30]) / 10, 2) == 0.60
    base = [json.loads(x) for x in (s1 / "base/evals.jsonl").read_text().splitlines()]
    assert round(sum(e["seconds"] for e in base)) == 91
    g = next(e for e in base if e["set"] == "gsm8k")
    assert round(g["accuracy"], 3) == 0.381
    assert json.loads((s1 / "tests.result.json").read_text())["minutes"] == 1.9
    doc = " ".join(DOC.read_text().split())
    for text in (
        "averaged 65.4 s over 30 steps",
        "fell from 200 tokens at step 0 to 140 at step 13, then grew to 246 at step 29",
        "from 0.17 at step 0 to 0.60 over steps 20-29",
        "took 91 s for both sets",
        "ended 1.9 min into its session",
        "The base model scored 0.381",
    ):
        assert text in doc, text


def test_the_kernel_trains_the_predicted_run(monkeypatch):
    from scripts import kaggle_rl_s2 as k

    monkeypatch.setattr(k, "SEED", "2")
    a = k.train_args("/o/train", "C").split()
    assert a[:4] == ["train", "--out", "/o/train", "C"]
    rest = [x for x in a[4:] if x != "--math500"]
    flags = dict(zip(rest[::2], rest[1::2], strict=True))
    assert "--math500" in a
    assert flags == {
        "--train-device": "cuda:0",
        "--backend": "nanoserve",
        "--reward": "exact",
        "--steps": "100",
        "--lr": "3e-6",
        "--seed": "2",
        "--eval-at": "0,25,50,75,100",
        "--deadline-s": "13500",
    }


# after Verifier 2's review of 66afb0a1


@pytest.mark.parametrize("seeds", [(0, 1, 1), (0, 0, 0), (1, 2, 2)])
def test_three_runs_that_are_not_seeds_0_1_and_2_are_not_measured(seeds):
    out = s.score([_run(seed=x) for x in seeds])
    assert out["verdict"] == "not measured"
    assert out["gsm8k_step100_mean"] is None
    assert not any(out["items"][i] for i in "12356")


def test_item_6_needs_one_commit_across_the_three_sessions():
    runs = _three()
    for r, c in zip(runs, "abc", strict=True):
        r["setup"]["sha"] = r["setup"]["sha_pinned"] = c * 40
    out = s.score(runs)
    assert not out["items"]["6"]
    assert out["verdict"] == "zero-RL improves GSM8K in our loop"


def test_item_6_needs_a_full_sha_and_exactly_100_steps():
    runs = _three()
    for r in runs:  # one commit, but a short SHA
        r["setup"]["sha"] = r["setup"]["sha_pinned"] = "abcdef1"
    assert not s.score(runs)["items"]["6"]
    runs = _three()
    runs[1] = _run(seed=1, steps=101)
    assert not s.score(runs)["items"]["6"]


def test_item_2_reads_the_gsm8k_step0_interval_not_math500s():
    runs = _three()
    for e in runs[0]["evals"]:
        if e["step"] == 0:
            e["ci95"] = [0.3, 0.53 if e["set"] == "gsm8k" else 0.2]
    out = s.score(runs)
    assert out["seeds"][0]["gsm8k_step0_ci95"] == [0.3, 0.53]
    assert not out["items"]["2"]


def test_item_5_window_starts_at_step_90():
    runs = _three()
    for st in runs[2]["steps"][90:]:
        st["completion_len_mean"] = 0.0 if st["step"] == 90 else 33.0
    # mean over 90-99 is 29.7: collapsed; 91-99 alone would read 33
    assert not s.score(runs)["items"]["5"]


def test_item_5_best_mean_is_over_five_steps():
    runs = _three()
    rw = [0.5] * 100
    rw[40:44] = [1.0] * 4  # best 5-step mean 0.9; a 4-step window reads 1.0
    rw[90:] = [0.46] * 10  # 0.46 >= 0.45 = 0.9 / 2: not collapsed
    for st, r in zip(runs[2]["steps"], rw, strict=True):
        st["reward_mean"] = r
    out = s.score(runs)
    assert out["seeds"][2]["best5_reward"] == pytest.approx(0.9)
    assert out["items"]["5"]


def test_the_deadline_leaves_the_cap_room_after_a_slow_setup():
    from scripts import kaggle_rl_s2 as k

    assert k.deadline_for(k.CAPS_S["train"]) == k.DEADLINE_S == 13500
    assert k.deadline_for(20000) == 13500
    assert k.deadline_for(12000) == 11100  # 15 min before the cut cap
    assert k.deadline_for(100) == 1
    assert "--deadline-s 11100" in k.train_args("/o", "C", 11100)
    assert "(cap 240 min)" in k.__doc__ and k.CAPS_S["train"] == 240 * 60


def test_the_pushed_prediction_stays_a_byte_prefix():
    import hashlib

    head = DOC.read_bytes()[:5527]
    assert hashlib.sha256(head).hexdigest() == (
        "6bc93c29d42cd6895d5c5bd93c7cf09cd15b28611cc183c6ec999ac8c1b84b53"
    )
    doc = " ".join(DOC.read_text().split())
    assert "## Addendum (2026-12-24, before the pin, after Verifier 2's review)" in doc
    assert "leaves the train part's cap 15 min after it" in doc
    # the doc as merged with the pin (PR 120) is a prefix too: later text
    # only appends
    merged = DOC.read_bytes()[:MERGED_BYTES]
    assert hashlib.sha256(merged).hexdigest() == MERGED_SHA256
    assert "## Addendum (2026-12-24, after the pin): what SimpleRL-Zoo trained" in doc
    assert "MATH levels 1 to 4 alone" in doc
    from scripts import kaggle_rl_s2 as k

    assert k.CAPS_S["train"] - k.DEADLINE_S == 15 * 60
