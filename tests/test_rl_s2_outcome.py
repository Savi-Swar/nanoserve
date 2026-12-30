"""RL session 2's outcome (Kaggle 2xT4, 2026-12-26, seeds 0, 1 and 2): the code
and doc it was scored with, and every figure the doc's outcome section and the
README row state, recomputed from the committed files."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import statistics
import subprocess

import pytest

from bench import rl_s2_summary as s
from tests.test_readme_numbers import directed

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results/rl_s2_t4"
DOC = ROOT / "docs/rl_s2_t4.md"
PIN = "836900a31ee4c78953521259021b34f39ea5193e"  # tag rl-s2-pin
SEEDS = (0, 1, 2)
# the doc before the outcome (prediction and both addenda) stays a byte prefix
BEFORE_OUTCOME_BYTES = 6948
BEFORE_OUTCOME_SHA256 = (
    "f8e8f2cbbb50212520eccc9f3c2fd4ff54a011e5bc46367c65fc4b7c161cb7bf"
)


def _summary() -> dict:
    return json.loads((OUT / "summary.json").read_text())


def _jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _json(p: pathlib.Path) -> dict:
    return json.loads(p.read_text())


def _seed(n: int) -> pathlib.Path:
    return OUT / f"seed{n}"


def _evals(n: int, step: int, name: str) -> dict:
    (e,) = [
        e
        for e in _jsonl(_seed(n) / "train/evals.jsonl")
        if e["step"] == step and e["set"] == name
    ]
    return e


def _gaps(n: int) -> list[dict]:
    return [r["extra"]["sampler_gap"] for r in _jsonl(_seed(n) / "train/steps.jsonl")]


def _kernel(n: int) -> list[dict]:
    return json.loads((_seed(n) / "kernel.log").read_text())


def _outcome() -> str:
    raw = DOC.read_text()
    return " ".join(raw[raw.index("## The outcome (2026-12-26)") :].split())


def _readme_row() -> str:
    for line in (ROOT / "README.md").read_text().splitlines():
        if line.startswith("| Zero-RL on GSM8K with nanoserve's rollouts"):
            return line
    raise AssertionError("README row missing")


def _sha(p: pathlib.Path, n: int | None = None) -> str:
    b = p.read_bytes()
    return hashlib.sha256(b if n is None else b[:n]).hexdigest()


def _git_sha(rev_path: str) -> str | None:
    """sha256 of a blob at a commit; None without git or the commit (an
    export or a shallow checkout)."""
    try:
        r = subprocess.run(
            ["git", "show", rev_path], cwd=ROOT, capture_output=True, check=False
        )
    except FileNotFoundError:
        return None
    return hashlib.sha256(r.stdout).hexdigest() if r.returncode == 0 else None


def _f3(x: float) -> str:
    return f"{x:.3f}"


def _acc(n: int, name: str, step: int) -> float:
    return _summary()["seeds"][n]["accuracy"][name][str(step)]


def _mean(name: str, step: int) -> float:
    return sum(_acc(n, name, step) for n in SEEDS) / len(SEEDS)


def test_the_pinned_scorer_kernel_and_doc():
    """The scorer and kernel are the pin's bytes; the doc up to the outcome
    stays a byte prefix and the outcome only appends."""
    assert _sha(DOC, BEFORE_OUTCOME_BYTES) == BEFORE_OUTCOME_SHA256
    raw = DOC.read_bytes()
    assert raw[BEFORE_OUTCOME_BYTES:].startswith(b"\n## The outcome (2026-12-26)\n")
    if _git_sha(f"{PIN}:bench/rl_s2_summary.py") is None:
        pytest.skip("no git history (an export or a shallow checkout)")
    for path in ("bench/rl_s2_summary.py", "scripts/kaggle_rl_s2.py"):
        assert _sha(ROOT / path) == _git_sha(f"{PIN}:{path}"), path
    assert _git_sha(f"{PIN}:docs/rl_s2_t4.md") == hashlib.sha256(raw[:6233]).hexdigest()


@pytest.mark.parametrize("n", SEEDS)
def test_each_seed_ran_the_pin_to_the_end(n):
    setup = _json(_seed(n) / "setup.result.json")
    assert setup["sha"] == setup["sha_pinned"] == PIN and setup["dirty"] == ""
    assert setup["seed"] == str(n)
    assert setup["gpu"] == "Tesla T4" and setup["gpus"] == "2"
    assert setup["revision_in_path"] is True
    assert "060db6499f32faf8b98477b0a26969ef7d8b9987" in setup["model_path"]
    tests = _json(_seed(n) / "tests.result.json")
    assert tests["ok"] and tests["rc"] == 0 and tests["failed"] == []
    assert tests["last"].startswith("151 passed")
    train = _json(_seed(n) / "train.result.json")
    assert train["rc"] == 0 and train["seed"] == n and train["steps"] == 100
    assert train["deadline_s"] == 13500
    steps = _jsonl(_seed(n) / "train/steps.jsonl")
    assert [r["step"] for r in steps] == list(range(100))
    cfg = _json(_seed(n) / "train/config.json")
    text = json.dumps(cfg)
    assert '"lr": 3e-06' in text
    log = "".join(e["data"] for e in _kernel(n))
    assert re.search(r"\nALL DONE in [0-9.]+ min; bundle at ", log)
    assert "HARD STOP" not in log.upper().replace("_", " ")


def test_the_seeds_differ_only_in_seed():
    def strip(c):
        return json.loads(
            json.dumps(c)
            .replace('"seed": 1', '"seed": 0')
            .replace('"seed": 2', '"seed": 0')
        )

    cfgs = [_json(_seed(n) / "train/config.json") for n in SEEDS]
    assert strip(cfgs[1]) == strip(cfgs[0]) == strip(cfgs[2])
    assert cfgs[0] != cfgs[1] != cfgs[2]


def test_the_committed_summary_is_the_scorers_output():
    runs = [s.load_dir(str(_seed(n))) for n in SEEDS]
    # through JSON, as --out writes it (tuples become lists)
    assert json.loads(json.dumps(s.score(runs))) == _summary()


def test_the_items_table_states_the_scored_figures():
    sm, out = _summary(), _outcome()
    assert sm["verdict"] == "zero-RL improves GSM8K in our loop"
    assert sm["items_held"] == 6 and all(sm["items"].values())
    assert (
        '**Verdict: "zero-RL improves GSM8K in our loop."** All six items hold.' in out
    )
    g100 = ", ".join(_f3(_acc(n, "gsm8k", 100)) for n in SEEDS)
    m100 = ", ".join(_f3(_acc(n, "math500", 100)) for n in SEEDS)
    assert (
        f"| 1. GSM8K at step 100, mean over seeds | {_f3(sm['gsm8k_step100_mean'])}"
        f" (seeds 0, 1, 2: {g100}) | 0.45 to 0.60 | yes |" in out
    )
    ci = _evals(0, 0, "gsm8k")["ci95"]
    assert all(_evals(n, 0, "gsm8k")["ci95"] == ci for n in SEEDS)
    assert all(_acc(n, "gsm8k", 100) > ci[1] for n in SEEDS)
    assert (
        f"above {_f3(ci[1])}, the top of its step-0 95% interval"
        f" ({_f3(ci[0])} to {_f3(ci[1])})" in out
    )
    assert (
        f"| 3. MATH-500 at step 100, mean over seeds |"
        f" {_f3(sm['math500_step100_mean'])} ({m100}) | 0.14 to 0.30 | yes |" in out
    )
    gap = sm["gap"]
    assert gap["steps"] == 300
    assert (
        f"medians over 300 logged steps | mean absolute difference"
        f" {gap['abs_mean_median']:.5f} nats; k3 KL {gap['kl_k3_median']:.1e};"
        f" share outside a 0.2 clip {gap['outside_clip_frac_median']:.0f} |" in out
    )
    seeds = sm["seeds"]
    tl = ", ".join(f"{r['tail_len']:.0f}" for r in seeds)
    tr = ", ".join(_f3(r["tail_reward"]) for r in seeds)
    b5 = ", ".join(_f3(r["best5_reward"]) for r in seeds)
    assert (
        f"mean length {tl} tokens; mean reward {tr} against best 5-step means"
        f" of {b5} |" in out
    )
    assert "tests passed (151 each), train part rc 0, 100 steps" in out


def test_the_accuracy_table_and_the_gain_sentence():
    out, sm = _outcome(), _summary()
    for step in (0, 25, 50, 75, 100):
        gs = " / ".join(_f3(_acc(n, "gsm8k", step)) for n in SEEDS)
        ms = " / ".join(_f3(_acc(n, "math500", step)) for n in SEEDS)
        row = (
            f"| {step} | {gs} | {_f3(_mean('gsm8k', step))} | {ms} |"
            f" {_f3(_mean('math500', step))} |"
        )
        assert row in out, row
    # the table's evaluation sizes
    for n in SEEDS:
        assert _evals(n, 100, "gsm8k")["n"] == 1319
        assert _evals(n, 100, "math500")["n"] == 500
    assert "GSM8K test, 1,319 problems; MATH-500, 500;" in out
    d25 = _mean("gsm8k", 25) - _mean("gsm8k", 0)
    d100 = _mean("gsm8k", 100) - _mean("gsm8k", 25)
    lo = min(_mean("gsm8k", st) for st in (50, 75, 100))
    hi = max(_mean("gsm8k", st) for st in (50, 75, 100))
    assert (
        f"rises {_f3(d25)} by step 25 and {_f3(d100)} more by step 100. From"
        f" step 50 on it stays between {_f3(lo)} and {_f3(hi)}." in out
    )
    assert d25 > 5 * d100  # "most of the gain comes in the first 25 steps"
    assert f"spread at step 100 is {_f3(sm['gsm8k_step100_spread'])}." in out


def test_the_read_with_care_figures():
    out, gap = _outcome(), _summary()["gap"]
    gaps = [_gaps(n) for n in SEEDS]
    allabs = [x["abs_mean"] for gs in gaps for x in gs]
    below = sum(a < 0.001 for a in allabs)
    assert (
        f"{gap['abs_mean_median']:.5f} nats, is"
        f" {gap['abs_mean_median'] - 0.001:.5f} above the band's 0.001 floor." in out
    )
    assert 0 < below < len(allabs) / 2
    assert (
        f"{below} of the {len(allabs)} steps fell below 0.001 (the lowest {min(allabs):.5f})"
        in out
    )
    pm = ", ".join(f"{statistics.median(x['abs_mean'] for x in gs):.5f}" for gs in gaps)
    assert f"seeds' own medians are {pm}." in out
    clipmax = max(x["outside_clip_frac"] for gs in gaps for x in gs)
    assert (
        f"at most {100 * clipmax:.3f}% of a step's tokens fell outside a 0.2 clip"
        in out
    )
    assert f"probability ratio was {gap['ratio_max_max']:.2f}." in out
    cis = [_evals(n, 100, "gsm8k")["ci95"] for n in SEEDS]
    half = min(c[1] - c[0] for c in cis) / 2
    assert (
        f"about {half:.3f} either side (seed 0: {_f3(cis[0][0])} to {_f3(cis[0][1])})"
        in out
    )
    moves = max(_mean("gsm8k", st) for st in (50, 75, 100)) - min(
        _mean("gsm8k", st) for st in (50, 75, 100)
    )
    assert moves < half  # "wider than the mean's moves after step 50"
    b0 = _evals(0, 0, "gsm8k")["boxed_rate"]
    bx = ", ".join(f"{_evals(n, 100, 'gsm8k')['boxed_rate']:.2f}" for n in SEEDS)
    assert f"rose from {b0:.2f} at step 0 to {bx} at step 100." in out
    assert (
        f"MATH-500 rose without MATH training,** {_f3(_mean('math500', 0))} to"
        f" {_f3(_summary()['math500_step100_mean'])}." in out
    )
    assert "36.7 to 49.5 on GSM8K" in out
    assert s.SIMPLERL_ZOO["gsm8k"] == (0.367, 0.495)
    spans = []
    for n in SEEDS:
        ev = _kernel(n)
        spans.append((ev[-1]["time"] - ev[0]["time"]) / 3600)
    sp = ", ".join(f"{x:.2f}" for x in spans)
    assert f"spanned {sp} hours by their kernel logs ({sum(spans):.2f} in all)" in out
    sm = ", ".join(f"{r['step_s_mean']:.1f}" for r in _summary()["seeds"])
    assert f"Steps averaged {sm} s, against the 90 s the budget assumed." in out


def test_the_readme_row():
    row, sm = _readme_row(), _summary()
    lo = min(_acc(n, "gsm8k", 100) for n in SEEDS)
    hi = max(_acc(n, "gsm8k", 100) for n in SEEDS)

    def down(v):  # the trained model's accuracy rounds down in README.md
        return directed(v, "{:.3f}", "down")

    # the base model's GSM8K accuracy rounds in its favour (up); its MATH-500
    # figure is exact at 3 places (tests/readme_numbers.json)
    base = directed(_acc(0, "gsm8k", 0), "{:.3f}", "up")
    assert (
        f"**GSM8K {base} → {down(sm['gsm8k_step100_mean'])}**"
        f" greedy on the test set (mean over seeds; {down(lo)} to {down(hi)} per"
        " seed, each above the base's confidence interval)" in row
    )
    assert (
        f"MATH-500 {_f3(_acc(0, 'math500', 0))} →"
        f" {down(sm['math500_step100_mean'])} without training on MATH" in row
    )
    assert row.endswith("| [rl_s2_t4.md](docs/rl_s2_t4.md) |")
