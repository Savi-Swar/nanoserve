"""rl.run's D-P-1 options (DECISIONS.md, D-P-1): MATH levels 1 to 4 as the
training set under SimpleRL-Zoo's simpler prompt, scored by the MATH checker,
and a sampled evaluation at temperature 1.0 and top-p 0.95 beside the greedy
one. The training loop itself runs on the GPU (the kernel's dry part)."""

from __future__ import annotations

import pathlib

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


class _Source:
    """rl.data's loaders, each returning one problem named after itself."""

    def math_l14(self):
        return [tasks.Problem("math_l14 q", tasks.math_normalize("\\frac{1}{5}"))]

    def gsm8k(self, split):
        return [tasks.Problem(f"gsm8k {split} q", "3")]

    def math500(self):
        return [tasks.Problem("math500 q", "7")]


def test_d_p_1_trains_on_math_under_the_simple_prompt(monkeypatch):
    a = _args(monkeypatch, "--train-set", "math_l14", "--prompt", "simple", "--math500")
    train, evals = run.build_sets(a, _Source())
    assert [p.question for p in train] == ["math_l14 q"]
    want = tasks.SIMPLE_TEMPLATE.format(question="math_l14 q")
    assert train[0].prompt == want
    assert set(evals) == {"gsm8k", "math500"}
    for name, (probs, _) in evals.items():
        assert probs[0].template == tasks.SIMPLE_TEMPLATE, name
    assert [p.question for p in evals["gsm8k"][0]] == ["gsm8k test q"]
    assert evals["math500"][1] is tasks.math_reward


def test_session_2s_sets_are_unchanged(monkeypatch):
    a = _args(monkeypatch)
    train, evals = run.build_sets(a, _Source())
    assert [p.question for p in train] == ["gsm8k train q"]
    assert train[0].template == tasks.TEMPLATES["boxed"]
    assert set(evals) == {"gsm8k"}  # no --math500


def test_each_evaluation_runs_and_records_its_settings(monkeypatch):
    a = _args(monkeypatch, "--sample-top-p", "0.95")
    assert run.eval_settings(a, "math500", False) == ("math500", 0.0, 1.0)
    assert run.eval_settings(a, "math500", True) == ("math500_sampled", 1.0, 0.95)
    # the record carries what the evaluation ran at; the scorer reads it
    src = (pathlib.Path(run.__file__)).read_text()
    assert '"temperature": temperature,' in src and '"top_p": top_p,' in src
    assert "temperature=temperature," in src and "top_p=top_p," in src
