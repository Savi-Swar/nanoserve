"""rl.run's D-P-1 options (DECISIONS.md, D-P-1): MATH levels 1 to 4 as the
training set under SimpleRL-Zoo's simpler prompt, scored by the MATH checker,
and a sampled evaluation at temperature 1.0 and top-p 0.95 beside the greedy
one. The training loop itself runs on the GPU (the kernel's dry part)."""

from __future__ import annotations

from rl import run, tasks


def _args(monkeypatch, *argv):
    got = {}
    monkeypatch.setattr(run, "cmd_train", lambda a: got.setdefault("a", a) and 0)
    run.main(["train", "--out", "/tmp/x", *argv])
    return got["a"]


def test_the_defaults_are_session_2s(monkeypatch):
    a = _args(monkeypatch)
    assert (a.train_set, a.prompt, a.sampled_at) == ("gsm8k", "boxed", "")
    assert (a.sample_temperature, a.sample_top_p) == (1.0, 0.95)


def test_the_d_p_1_flags_parse(monkeypatch):
    a = _args(
        monkeypatch, "--train-set", "math_l14", "--prompt", "simple",
        "--sampled-at", "100", "--sample-top-p", "0.95",
    )  # fmt: skip
    assert (a.train_set, a.prompt, a.sampled_at, a.sample_top_p) == (
        "math_l14", "simple", "100", 0.95,
    )  # fmt: skip


def test_math_training_is_scored_by_the_math_checker():
    p = tasks.Problem("q", tasks.math_normalize("\\frac{1}{5}"))
    text = "so the answer is $\\boxed{\\frac15}$"
    math_r, gsm_r = run._reward("exact", "math_l14"), run._reward("exact")
    assert math_r(text, p, 0) == tasks.math_reward(text, p)
    assert gsm_r(text, p, 0) == tasks.exact_reward(text, p)
    # a fraction the GSM8K checker cannot read is the MATH checker's case
    q = tasks.Problem("q", tasks.math_normalize("\\frac{1}{5}"))
    assert math_r("$\\boxed{\\frac{1}{5}}$", q, 0) == 1.0
