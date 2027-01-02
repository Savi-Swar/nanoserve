"""D-P-1's outcome (Kaggle 2xT4, 2027-01-02, seeds 0, 1 and 2): the code and
doc it was scored with, and every figure the doc's outcome section and the
README row state, recomputed from the committed files.

The outcome section is rendered here from the raw files and summary.json and
compared to the doc byte for byte, so no figure in it is typed by hand. The
other tests check what its words claim. Rounding: a trained score rounds
down, the base's and the gap to the paper round up, and a spread or an
interval rounds outward."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import subprocess

from bench import rl_dp1_summary as s
from tests.test_readme_numbers import directed

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results/rl_dp1_t4"
DOC = ROOT / "docs/rl_dp1_t4.md"
PIN = "e0f5a04a9d104eb1331b2783abcd8cde89579562"  # tag rl-dp1-pin-3
FIRST_PIN = "da32957dfd0bdceac5c05864d02e7c5764e97f0b"  # tag rl-dp1-pin
HEADING = "## The outcome (2027-01-02)"
# the prediction and its addenda as merged with the pin (PR 152) stay a prefix
BEFORE_OUTCOME_BYTES = 14978
BEFORE_OUTCOME_SHA256 = (
    "05b3681511a00a72f5f7d145133e3c126df8492676b40d45e7e4750e1509899e"
)
README_PREFIX = "| SimpleRL-Zoo's Qwen2.5-0.5B row, attempted"
NAMES = {"gsm8k": "GSM8K", "math500": "MATH-500"}
FAILED = ("failed_v1/seed0", "failed_v1/seed1", "failed_v2/seed0")


def _json(p: pathlib.Path):
    return json.loads(p.read_text())


def _jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _git_blob(rev_path: str) -> bytes | None:
    """A blob at a commit; None without git or the commit (an export or a
    shallow checkout). GIT_* variables are dropped so a hook's GIT_DIR or
    GIT_INDEX_FILE cannot point git at another repository."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        r = subprocess.run(
            ["git", "show", rev_path],
            cwd=ROOT,
            capture_output=True,
            check=False,
            env=env,
        )
    except FileNotFoundError:
        return None
    return r.stdout if r.returncode == 0 else None


def dn(x: float, n: int = 3) -> str:
    return directed(x, f"{{:.{n}f}}", "down")


def up(x: float, n: int = 3) -> str:
    return directed(x, f"{{:.{n}f}}", "up")


def span(lo: float, hi: float, n: int = 3) -> str:
    return f"{dn(lo, n)} to {up(hi, n)}"


def _runs() -> list[pathlib.Path]:
    return [RES / f"seed{i}" for i in s.SEEDS]


def _summary() -> dict:
    return _json(RES / "summary.json")


def _evals(run: pathlib.Path) -> dict:
    return {(e["step"], e["set"]): e for e in _jsonl(run / "train/evals.jsonl")}


def _steps(run: pathlib.Path) -> list[dict]:
    return _jsonl(run / "train/steps.jsonl")


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs)


def _hours(run: pathlib.Path) -> float:
    return _json(run / "kernel.log")[-1]["time"] / 3600


def _facts() -> dict:
    sm, steps = _summary(), [_steps(r) for r in _runs()]
    return {
        "steps": steps,
        "tied": [sum(x["rows_trained"] == 0 for x in st) for st in steps],
        "learning": [min(x["groups_learning"] for x in st) for st in steps],
        "step_s": [_mean(x["step_s"] for x in st) for st in steps],
        "slowest": max(x["step_s"] for st in steps for x in st),
        "hours": [_hours(r) for r in _runs()],
        "failed_hours": sum(_hours(RES / f) for f in FAILED),
        "ntests": {_json(r / "tests.result.json")["last"].split()[0] for r in _runs()},
        "tail_len": [r["tail_len"] for r in sm["seeds"]],
        "tail_reward": [r["tail_reward"] for r in sm["seeds"]],
        "best5": [r["best5_reward"] for r in sm["seeds"]],
    }


def _three(xs, f=str) -> str:
    return ", ".join(f(x) for x in xs)


def _items(sm: dict, f: dict) -> list[str]:
    """The item table's rows."""
    m, reps = sm["means"], sm["seeds"]

    def seeds(key: str, r=dn) -> str:
        return _three([x["accuracy"][key] for x in reps], r)

    def mean_row(i: int, name: str, step: int, key: str, band, r=dn) -> str:
        return (
            f"| {i}. {name} | {r(m[f'{step}/{key}']['mean'])}"
            f" ({seeds(f'{step}/{key}', r)}) | {band[0]:.2f} to {band[1]:.2f} |"
            f" {yes(i)} |"
        )

    def yes(i: int) -> str:
        return "yes" if sm["items"][str(i)] else "no"

    top = {x["math500_step0_ci95"][1] for x in reps}
    assert len(top) == 1
    b = s.BANDS
    return [
        mean_row(1, "GSM8K, greedy, step 100", 100, "gsm8k", b["gsm8k"]),
        mean_row(2, "MATH-500, greedy, step 100", 100, "math500", b["math500"]),
        mean_row(
            3, "GSM8K, sampled, step 100", 100, "gsm8k_sampled", b["gsm8k_sampled"]
        ),
        mean_row(
            4,
            "MATH-500, sampled, step 100",
            100,
            "math500_sampled",
            b["math500_sampled"],
        ),
        "| 5. Training on MATH improves MATH-500 | greedy step 100:"
        f" {seeds('100/math500')} | every seed above {up(top.pop())}, the top of"
        f" its step-0 95% interval | {yes(5)} |",
        f"| 6. The base model, greedy, step 0 | GSM8K {up(m['0/gsm8k']['mean'])};"
        f" MATH-500 {up(m['0/math500']['mean'])} | 0.30 to 0.42; 0.09 to 0.19 |"
        f" {yes(6)} |",
        f"| 7. No seed collapses, steps 90 to 99 | mean length"
        f" {_three(f['tail_len'], lambda x: f'{x:.0f}')} tokens; mean reward"
        f" {_three(f['tail_reward'], dn)} against best 5-step means of"
        f" {_three(f['best5'], up)} | length at least {s.COLLAPSE_LEN}; reward at"
        f" least half the best | {yes(7)} |",
        f"| 8. The sessions ran as planned | seeds 0, 1 and 2 at one pinned commit"
        f" with a clean tree, {min(f['ntests'])} tests passed in each, train part"
        " rc 0, 100 steps, all six evaluations over the full sets, the planned"
        f" settings | every check | {yes(8)} |",
    ]


def _eval_rows() -> list[str]:
    out = []
    for step, name in s.EVALS:
        base = name.removesuffix("_sampled")
        how = "sampled" if name.endswith("_sampled") else "greedy"
        r = up if step == 0 else dn
        for i, run in zip(s.SEEDS, _runs()):
            e = _evals(run)[(step, name)]
            out.append(
                f"| {NAMES[base]} | {step} | {how} | {i} | {r(e['accuracy'])} |"
                f" {span(*e['ci95'])} | {e['mean_len']:.0f} |"
                f" {r(e['boxed_rate'])} |"
            )
    return out


def _tens(f: dict) -> list[str]:
    """Reward, length and step time, means over ten steps."""
    out = []
    for lo in range(0, 100, 10):
        part = [st[lo : lo + 10] for st in f["steps"]]
        cells = [
            " / ".join(dn(_mean(x["reward_mean"] for x in p)) for p in part),
            " / ".join(
                f"{_mean(x['completion_len_mean'] for x in p):.0f}" for p in part
            ),
            " / ".join(up(_mean(x["step_s"] for x in p), 1) for p in part),
        ]
        out.append(f"| {lo} to {lo + 9} | {' | '.join(cells)} |")
    return out


def render() -> str:
    """The doc's outcome section, from the committed files."""
    sm, f = _summary(), _facts()
    m, gap, p = sm["means"], sm["gap_to_paper"], s.PAPER
    gs, ms = m["100/gsm8k_sampled"], m["100/math500_sampled"]
    seed1 = _evals(_runs()[1])[(100, "gsm8k_sampled")]
    inside = sm["paper_base_inside_ci"]
    assert all(inside.values())
    boxed = {
        k: [_evals(r)[k]["boxed_rate"] for r in _runs()]
        for k in ((0, "gsm8k"), (100, "gsm8k"), (0, "math500"), (100, "math500"))
    }
    o = [
        "",
        HEADING,
        "",
        "Run on Kaggle's two T4s on 2027-01-02, one session per seed, each at the",
        f"pinned commit {PIN} (tag rl-dp1-pin-3).",
        "Verifier 2 cleared it before the first push. The scorer is the first pin's,",
        "byte for byte.",
        "",
        "- **results/rl_dp1_t4/seed0/, seed1/ and seed2/:** each session's raw",
        "  output, plus the kernel log.",
        "- **results/rl_dp1_t4/summary.json:** the frozen scorer's output over the",
        "  three.",
        "",
        f'**Verdict: "{sm["verdict"]}."** This is the predicted',
        f"verdict, and {sm['items_held']} of 8 items hold. Sampled at step 100, the"
        " three-seed means are:",
        "",
        "| | Ours | 95% interval | The paper | Short by |",
        "|---|---|---|---|---|",
        f"| GSM8K | {dn(gs['mean'])} | {span(*gs['ci95'])} | {p['gsm8k'][1]} |"
        f" {up(gap['gsm8k'])} |",
        f"| MATH-500 | {dn(ms['mean'])} | {span(*ms['ci95'])} |"
        f" {p['math500'][1]} | {up(gap['math500'])} |",
        "",
        "Scores are shares of problems solved. A trained score is rounded down, the",
        "base's score and the gap are rounded up, and intervals outward. The intervals",
        "resample the problems, not the training seeds. Both of the paper's scores lie",
        "above ours. One seed alone would not show that on GSM8K: seed 1's interval,",
        f"{span(*seed1['ci95'])}, contains {p['gsm8k'][1]}.",
        "",
        "| Item | Measured (seeds 0, 1, 2) | Band or rule | Holds |",
        "|---|---|---|---|",
        *_items(sm, f),
        "",
        "**The starting point agrees with the paper's.** Its baselines,"
        f" {p['gsm8k'][0]} on GSM8K",
        f"and {p['math500'][0]} on MATH-500, are both inside our step-0 intervals",
        f"({span(*m['0/gsm8k']['ci95'])} and {span(*m['0/math500']['ci95'])}). That"
        " points away from the prompt",
        "and the base model's grading as the cause of the gap. It cannot show that the",
        "two graders agree on a trained model.",
        "",
        "**The candidates for the gap** are the differences the setup names: a",
        "sixteenth of the paper's batch, 6,400 problems in all, and a 512-token limit",
        "in training and evaluation; our choices of GRPO normalization, learning rate",
        "and no KL term; and our grader on a trained model. This run does not",
        "separate them.",
        "",
        "**Every evaluation.** Each over the full set (1,319 GSM8K problems, 500",
        "MATH-500). Length is in tokens; boxed is the share of answers in a"
        " `\\boxed{}`.",
        "Step 0 is the same base model in every seed.",
        "",
        "| Set | Step | Decoding | Seed | Solved | 95% interval | Length | Boxed |",
        "|---|---|---|---|---|---|---|---|",
        *_eval_rows(),
        "",
        "**Training, by tens of steps** (seeds 0 / 1 / 2):",
        "",
        "| Steps | Reward | Completion length, tokens | Step time, s |",
        "|---|---|---|---|",
        *_tens(f),
        "",
        "**Read with care:**",
        "",
        "- **Format and reasoning are not separated.** The share of greedy answers"
        " in a",
        f"  `\\boxed{{}}` rose from {up(boxed[(0, 'gsm8k')][0])} to"
        f" {_three(boxed[(100, 'gsm8k')], dn)} on GSM8K, and from"
        f" {up(boxed[(0, 'math500')][0])} to",
        f"  {_three(boxed[(100, 'math500')], dn)} on MATH-500, without a format"
        " reward. The grader",
        "  reads the last number when nothing is boxed, but a MATH answer that is"
        " not a",
        "  number scores only when boxed, so part of the gain may be format.",
        "- **No step was all ties.** A step whose 64 groups are all right or all wrong",
        f"  trains on nothing. That happened in {_three(f['tied'])} of 100 steps;"
        " the fewest",
        f"  groups with a mix of right and wrong answers in any step was"
        f" {_three(f['learning'])}.",
        "- **Three sessions failed before these,** on two bugs of ours in the"
        " trainer (the",
        "  sections above). They took"
        f" {up(f['failed_hours'], 2)} h, and none reached a step-100",
        "  evaluation or was scored.",
        f"- **Time:** the sessions ran {_three(f['hours'], lambda x: up(x, 2))} h"
        " by their kernel logs,",
        "  against 2.7 to 3.5 h expected. Steps averaged"
        f" {_three(f['step_s'], lambda x: up(x, 1))} s, against",
        f"  90 to 115 s, and the slowest took {up(f['slowest'], 1)} s.",
        '- **Three seeds, one configuration,** as "Limits" says.',
        "",
    ]
    return "\n".join(o)


def test_the_pinned_code_and_doc():
    raw = DOC.read_bytes()
    assert len(raw) > BEFORE_OUTCOME_BYTES
    assert _sha(raw[:BEFORE_OUTCOME_BYTES]) == BEFORE_OUTCOME_SHA256
    assert raw[BEFORE_OUTCOME_BYTES:].startswith(f"\n{HEADING}\n".encode())
    if _git_blob(f"{PIN}:docs/rl_dp1_t4.md") is None:
        return  # an export or a shallow checkout: the sha256 above still holds
    assert _git_blob(f"{PIN}:docs/rl_dp1_t4.md") == raw[:BEFORE_OUTCOME_BYTES]
    # the scorer never changed after the prediction; the trainer and the
    # kernel are the ones the sessions ran
    scorer = "bench/rl_dp1_summary.py"
    now = (ROOT / scorer).read_bytes()
    assert now == _git_blob(f"{PIN}:{scorer}")
    first = _git_blob(f"{FIRST_PIN}:{scorer}")
    assert first is None or now == first


def test_each_session_ran_the_pin_to_the_end():
    for i, run in zip(s.SEEDS, _runs()):
        setup = _json(run / "setup.result.json")
        assert setup["sha"] == setup["sha_pinned"] == PIN and setup["dirty"] == ""
        assert setup["seed"] == str(i)
        assert (setup["gpu"], setup["gpus"]) == ("Tesla T4", "2")
        assert setup["revision_in_path"] is True
        assert "060db6499f32faf8b98477b0a26969ef7d8b9987" in setup["model_path"]
        tests = _json(run / "tests.result.json")
        assert tests["ok"] and tests["rc"] == 0 and tests["failed"] == []
        assert tests["last"].startswith("182 passed") and "skip" not in tests["last"]
        assert _json(run / "dry.result.json")["rc"] == 0
        train = _json(run / "train.result.json")
        assert (train["rc"], train["seed"], train["steps"]) == (0, i, 100)
        assert [x["step"] for x in _steps(run)] == list(range(100))
        ev = _jsonl(run / "train/evals.jsonl")
        assert sorted((e["step"], e["set"]) for e in ev) == sorted(s.EVALS)
        for e in ev:
            assert len(e["correct"]) == e["n"] == s.N[e["set"].removesuffix("_sampled")]
            assert abs(sum(e["correct"]) / e["n"] - e["accuracy"]) < 1e-12
        # the full-size memory check ran, and left a tenth of each GPU free
        log = "".join(x["data"] for x in _json(run / "kernel.log"))
        peaks = re.findall(
            r"MEMORY ([a-z ]+), GPU (\d): peak [\d.]+ of 14.56 GiB \(([\d.]+)%\)", log
        )
        assert len(set(peaks)) == 8 and all(float(x[2]) < 90 for x in peaks)
        assert "HARD STOP" not in log and "OutOfMemoryError" not in log


def test_the_committed_summary_is_the_scorers_output():
    runs = [s.load_dir(str(r)) for r in _runs()]
    assert json.loads(json.dumps(s.score(runs))) == _summary()


def test_the_outcome_section_is_rendered_from_the_files():
    raw = DOC.read_text()
    assert raw[raw.index(f"\n{HEADING}\n") :] == render()


def test_the_words_of_the_outcome():
    sm, f = _summary(), _facts()
    assert sm["verdict"] == s.VERDICTS["short"]
    assert all(v > 0 for v in sm["gap_to_paper"].values())
    # "both of the paper's scores lie above ours", and seed 1's does not show it
    for n, (_, paper) in s.PAPER.items():
        assert sm["means"][f"100/{n}_sampled"]["ci95"][1] < paper
    alone = {
        (i, n): _evals(r)[(100, f"{n}_sampled")]["ci95"]
        for i, r in zip(s.SEEDS, _runs())
        for n in s.PAPER
    }
    holds = {k for k, (lo, hi) in alone.items() if lo <= s.PAPER[k[1]][1] <= hi}
    assert holds == {(1, "gsm8k")}
    # "the same base model in every seed"
    e0 = [_evals(r) for r in _runs()]
    for n in s.SETS:
        assert e0[0][(0, n)]["correct"] == e0[1][(0, n)]["correct"]
        assert e0[0][(0, n)]["correct"] == e0[2][(0, n)]["correct"]
    # "no step was all ties", and the tests counted alike in each session
    assert f["tied"] == [0, 0, 0] and len(f["ntests"]) == 1
    # "none reached a step-100 evaluation": no failed session left evaluations
    for name in FAILED:
        assert not (RES / name / "evals.jsonl").exists()
        t = RES / name / "train.result.json"
        assert not t.exists() or _json(t)["rc"] != 0
    # "a sixteenth of the paper's batch, 6,400 problems"
    for run in _runs():
        a = _json(run / "train/config.json")["args"]
        assert a["prompts"] * 16 == 1024 and a["prompts"] * a["steps"] == 6400
        assert a["max_tokens"] == a["eval_tokens"] == 512
    # faster than the budget's "2.7 to 3.5 h" and "90 to 115 s"
    assert max(f["hours"]) < 2.7 and max(f["step_s"]) < 90


def _readme_row() -> str:
    rows = [
        x
        for x in (ROOT / "README.md").read_text().splitlines()
        if x.startswith(README_PREFIX)
    ]
    assert len(rows) == 1, "README row missing or doubled"
    return rows[0]


def readme_row() -> str:
    sm = _summary()
    m, p = {k: v["mean"] for k, v in sm["means"].items()}, s.PAPER
    return (
        f"{README_PREFIX} (Kaggle, two T4s, Qwen2.5-0.5B base, GRPO on MATH"
        " levels 1 to 4 with nanoserve's rollouts, three seeds) | **Short of the"
        f" paper's scores, as predicted:** GSM8K {dn(m['100/gsm8k_sampled'])}"
        f" against {p['gsm8k'][1]} and MATH-500 {dn(m['100/math500_sampled'])}"
        f" against {p['math500'][1]}, sampled, mean over seeds. Each step used a"
        " sixteenth of the paper's batch, and answers stopped at 512 tokens"
        " against its 8,192 in training. Against the base model, greedy: GSM8K"
        f" {up(m['0/gsm8k'])} → {dn(m['100/gsm8k'])} and MATH-500"
        f" {up(m['0/math500'])} → {dn(m['100/math500'])}; part of that may be"
        " answer format | the paper's Table 1"
        " (arXiv 2503.18892v3), and the same base model before training |"
        " [rl_dp1_t4.md](docs/rl_dp1_t4.md) |"
    )


def test_the_readme_row():
    assert _readme_row() == readme_row()
    lines = (ROOT / "README.md").read_text().splitlines()
    i = next(k for k, x in enumerate(lines) if x.startswith(README_PREFIX))
    assert lines[i - 1].startswith("| Zero-RL on GSM8K with nanoserve's rollouts")
