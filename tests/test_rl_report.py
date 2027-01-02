"""docs/rl_report.md (DECISIONS.md, D-P-4): every number on the page maps to a
committed result.

The accuracy table is rendered here from results/rl_s2_t4/summary.json and
compared row by row. Every other number token on the page (found the way
tests/test_readme_numbers.py finds them, with the table taken out) has an
entry below with each of its meanings: an expression over committed files,
formatted and compared to the token, or a label that is not a measurement,
with the reason. The page fails on an unmapped number, a wrong one, or an
entry it no longer uses. The last tests check what the prose's words claim.
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

import pytest

from bench import rl_s4_summary as s4
from tests.test_readme_numbers import directed, lossy, readme_numbers

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs/rl_report.md"
S2 = "results/rl_s2_t4/summary.json"
S4 = "results/rl_s4_t4/summary.json"
S5 = "results/rl_s5_t4/summary.json"
P1 = "results/rl_dp1_t4/summary.json"
S1 = "results/rl_s1_t4/summary.json"
D3 = "results/rl_dp3_systems/systems.json"
C2 = "results/rl_s2_t4/seed0/train/config.json"
SEEDS = (0, 1, 2)
STEPS = ("0", "25", "50", "75", "100")
TABLE_HEAD = "| Step | GSM8K, seeds 0, 1, 2 |"
DP1_HEAD = "| Sampled, three-seed mean |"
WORDS_MAX = 800  # one page

LABEL = "a seed's or a step's name in the table, not a measurement"

# token -> its meanings: ("expr", python over committed files, format) or
# ("literal", why it is not a measurement). A format that drops digits ends in
# "down" or "up", the README manifest's rule: our gains round down, the base's
# scores and our costs up, and a range outward.
MEANINGS: dict[str, list[tuple[str, str, str]]] = {
    "0": [("literal", LABEL, "")],
    "1": [
        ("literal", LABEL, ""),
        ("expr", f"j('{S4}')['part2']['shift_ci95'][1]", "{:.0f}"),
        ("expr", f"j('{C2}')['cfg']['temperature']", "{:.0f}"),
    ],
    "2": [
        ("literal", LABEL, ""),
        ("expr", f"-j('{S4}')['part2']['shift_ci95'][0]", "{:.0f}"),
        ("expr", f"j('{S5}')['part3']['width']", "{:d}"),
    ],
    "3": [("expr", f"j('{S4}')['part3']['width']", "{:d}")],
    "4": [("expr", "s4.WIDTH_BAND[0]", "{:d}")],
    "8": [
        ("expr", f"j('{C2}')['cfg']['group']", "{:d}"),
        ("expr", f"j('{S4}')['items_held']", "{:d}"),
    ],
    "10": [
        ("expr", f"len(j('{S4}')['items'])", "{:d}"),
        ("expr", f"j('{S4}')['part3']['best_window_start']", "{:d}"),
    ],
    "12": [
        (
            "expr",
            f"j('{S4}')['part3']['best_window_start'] + j('{S4}')['part3']['width'] - 1",
            "{:d}",
        ),
        ("expr", "s4.WIDTH_BAND[1]", "{:d}"),
        ("expr", "s4.SECOND_HALF", "{:d}"),
    ],
    "5": [
        ("literal", "session 5's name, not a measurement", ""),
        ("expr", f"j('{S5}')['items_held']", "{:d}"),
        ("expr", f"len(j('{S5}')['items'])", "{:d}"),
    ],
    "13": [
        ("expr", f"j('{S4}')['part2']['l90']['base']", "{:d}"),
        ("expr", f"j('{S5}')['part2']['l90']['base']", "{:d}"),
        ("expr", f"j('{S5}')['part2']['l90']['trained']", "{:d}"),
    ],
    "14": [("expr", f"j('{S4}')['part2']['l90']['trained']", "{:d}")],
    "25": [("literal", LABEL, "")],
    "64": [("expr", f"j('{C2}')['cfg']['prompts']", "{:d}")],
    "95": [("literal", "the confidence level of an interval, not a measurement", "")],
    "100": [
        ("expr", f"j('{C2}')['cfg']['steps']", "{:d}"),
        ("expr", "cfg1(0)['steps']", "{:d}"),
        ("literal", LABEL, ""),
    ],
    "291": [("expr", f"j('{S4}')['part3']['n']", "{:d}")],
    "500": [("expr", "ev2(0, 100, 'math500')['n']", "{:d}")],
    "512": [
        ("expr", f"j('{C2}')['cfg']['max_tokens']", "{:d}"),
        ("expr", "cfg1(0)['max_tokens']", "{:d}"),
    ],
    "1,319": [("expr", "ev2(0, 100, 'gsm8k')['n']", "{:,}")],
    "0.027": [
        (
            "expr",
            "max(ev2(n, 100, 'gsm8k')['ci95'][1] - ev2(n, 100, 'gsm8k')['ci95'][0]"
            " for n in (0, 1, 2)) / 2",
            "{:.3f} up",
        )
    ],
    "0.376": [("expr", f"j('{P1}')['means']['0/gsm8k']['mean']", "{:.3f} up")],
    "0.490": [("expr", f"j('{P1}')['means']['100/gsm8k']['mean']", "{:.3f} down")],
    "0.146": [("expr", f"j('{P1}')['means']['0/math500']['mean']", "{:.3f} up")],
    "0.255": [("expr", f"j('{P1}')['means']['100/math500']['mean']", "{:.3f} down")],
    "0.406": [("expr", f"j('{S1}')['base']['gsm8k']['ci95'][1]", "{:.3f} up")],
    "0.136": [("expr", f"100 * max(j('{S4}')['part1']['rel'])", "{:.3f} up")],
    "0.292": [("expr", f"j('{S4}')['part1']['share']", "{:.3f} up")],
    "0.25": [
        ("expr", f"len(j('{S4}')['part1']['top_quarter']) / s4.N_LAYERS", "{:.2f}")
    ],
    "0.533": [("expr", f"j('{S4}')['part3']['best_window_recovery']", "{:.3f} down")],
    "0.377": [("expr", f"min(j('{S4}')['part3']['random_recoveries'])", "{:.3f} down")],
    "0.477": [("expr", f"max(j('{S4}')['part3']['random_recoveries'])", "{:.3f} up")],
    "0.230": [("expr", "ev4(100)['boxed_rate']", "{:.3f} up")],
    "0.960": [("expr", "ev2(0, 100, 'gsm8k')['boxed_rate']", "{:.3f} down")],
    "0.967": [("expr", f"j('{S5}')['boxed']['100']", "{:.3f} down")],
    "0.519": [("expr", f"j('{S5}')['gsm8k']['step100']", "{:.3f} down")],
    "1.86": [("expr", f"j('{S1}')['bench']['ratio_median']", "{:.2f} down")],
    "1.70": [("expr", f"min(j('{S1}')['bench']['ratio_by_round'])", "{:.2f} down")],
    "1.90": [("expr", f"max(j('{S1}')['bench']['ratio_by_round'])", "{:.2f} down")],
    "1.73": [("expr", f"j('{S1}')['inloop']['rollout_ratio']", "{:.2f} down")],
    "1.34": [("expr", f"j('{S1}')['inloop']['step_ratio']", "{:.2f} down")],
    "73.0": [("expr", f"j('{S1}')['inloop']['step_s_mean']['nanoserve']", "{:.1f} up")],
    "97.9": [("expr", f"j('{S1}')['inloop']['step_s_mean']['hf']", "{:.1f} down")],
    "0.29": [("expr", f"j('{S1}')['inloop']['sync_s_median']", "{:.2f} up")],
    "0.4": [("expr", f"100 * j('{S1}')['inloop']['sync_share']", "{:.1f} up")],
    "0.59": [
        (
            "expr",
            "100 * max(r['sync_share_step_max'] for r in"
            f" j('{D3}')['session2'].values())",
            "{:.2f} up",
        )
    ],
}


@cache
def j(path: str):
    return json.loads((ROOT / path).read_text())


def _jsonl(path: str) -> list[dict]:
    return [json.loads(x) for x in (ROOT / path).read_text().splitlines() if x]


def ev2(seed: int, step: int, name: str) -> dict:
    (e,) = [
        e
        for e in _jsonl(f"results/rl_s2_t4/seed{seed}/train/evals.jsonl")
        if e["step"] == step and e["set"] == name
    ]
    return e


def cfg1(seed: int) -> dict:
    return j(f"results/rl_dp1_t4/seed{seed}/train/config.json")["args"]


def ev4(step: int) -> dict:
    (e,) = [
        e for e in _jsonl("results/rl_s4_t4/train/evals.jsonl") if e["step"] == step
    ]
    return e


def evaluate(expr: str):
    env = {"j": j, "ev2": ev2, "ev4": ev4, "cfg1": cfg1, "s4": s4}
    builtins = {"min": min, "max": max, "len": len, "sum": sum}
    return eval(expr, {"__builtins__": builtins, **env})  # noqa: S307 (committed)


def _page() -> str:
    return PAGE.read_text()


def _table_rows(head: str) -> list[str]:
    lines = _page().splitlines()
    i = lines.index(next(x for x in lines if x.startswith(head)))
    rows = []
    for x in lines[i + 2 :]:
        if not x.startswith("|"):
            break
        rows.append(x)
    return rows


def _without_tables() -> str:
    """The page with each table that a test renders in full taken out."""
    page = _page()
    for head in (TABLE_HEAD, DP1_HEAD):
        for row in [
            next(x for x in page.splitlines() if x.startswith(head)),
            *_table_rows(head),
        ]:
            page = page.replace(row, "")
    return page


def _acc(n: int, name: str, step: str) -> float:
    return j(S2)["seeds"][n]["accuracy"][name][step]


def _mean(name: str, step: str) -> float:
    return sum(_acc(n, name, step) for n in SEEDS) / len(SEEDS)


def accuracy_table() -> list[str]:
    want = []
    for step in STEPS:
        way = "up" if step == "0" else "down"  # the base up, a trained score down

        def f(x: float, way: str = way) -> str:
            return directed(x, "{:.3f}", way)

        g = ", ".join(f(_acc(n, "gsm8k", step)) for n in SEEDS)
        m = ", ".join(f(_acc(n, "math500", step)) for n in SEEDS)
        want.append(
            f"| {step} | {g} | {f(_mean('gsm8k', step))} | {m} |"
            f" {f(_mean('math500', step))} |"
        )
    return want


def replication_table() -> list[str]:
    sm, want = j(P1), []
    for name, label in (("gsm8k", "GSM8K"), ("math500", "MATH-500")):
        m = sm["means"][f"100/{name}_sampled"]
        lo, hi = m["ci95"]
        want.append(
            f"| {label} | {directed(m['mean'], '{:.3f}', 'down')} |"
            f" {directed(lo, '{:.3f}', 'down')} to {directed(hi, '{:.3f}', 'up')} |"
            f" {sm['paper'][name][1]:.3f} |"
        )
    return want


def test_the_accuracy_table_is_session_2s():
    assert _table_rows(TABLE_HEAD) == accuracy_table()
    # the steps are session 2's evaluation points
    assert j(C2)["args"]["eval_at"] == ",".join(STEPS)


def test_the_replication_table_is_d_p_1s():
    assert _table_rows(DP1_HEAD) == replication_table()


def test_every_number_is_mapped():
    found = readme_numbers(_without_tables())
    assert found == set(MEANINGS), (
        f"unmapped: {sorted(found - set(MEANINGS))};"
        f" unused: {sorted(set(MEANINGS) - found)}"
    )


@pytest.mark.parametrize("token", sorted(MEANINGS))
def test_each_meaning_matches_its_source(token):
    for kind, what, fmt in MEANINGS[token]:
        if kind == "literal":
            assert len(what) > 10
            continue
        fmt, _, way = fmt.partition(" ")
        value = evaluate(what)
        if not way:
            assert not lossy(value, fmt), f"{what}: say which way it rounds"
            assert fmt.format(value) == token, what
        else:
            assert directed(value, fmt, way) == token, what


def test_the_prose_says_what_the_numbers_show():
    page = " ".join(_page().split())
    # every seed ends above the top of the base's interval
    top = j(S1)["base"]["gsm8k"]["ci95"][1]
    assert all(_acc(n, "gsm8k", "100") > top for n in SEEDS)
    shown = directed(top, "{:.3f}", "up")
    assert f"Every seed ends above {shown}, the top of the base model's 95%" in page
    # most of the gain comes in the first 25 steps
    d25 = _mean("gsm8k", "25") - _mean("gsm8k", "0")
    assert d25 > 5 * (_mean("gsm8k", "100") - _mean("gsm8k", "25"))
    # MATH-500 rose; session 2 trained on GSM8K prompts only
    assert _mean("math500", "100") > _mean("math500", "0")
    # session 4's verdict and its two failed items
    sm4 = j(S4)
    assert sm4["verdict"] == "mixed" and sm4["part2"]["reading"] == "no shift"
    assert '"mixed": 8 of the 10 predicted items held.' in page
    # the window starts in the first half; its last layer is the second's first
    p3 = sm4["part3"]
    start, width = p3["best_window_start"], p3["width"]
    assert start < s4.SECOND_HALF == start + width - 1
    assert (
        f"{width} adjacent layers, {start} to {start + width - 1}, a window"
        " starting in the first half, restore half of the"
    ) in page
    lo, hi = s4.WIDTH_BAND
    assert (
        f"Predicted: {lo} to {hi} layers, starting at layer {s4.SECOND_HALF} or later."
    ) in page
    assert not sm4["items"]["8"] and not sm4["items"]["9"]
    assert sm4["part3"]["best_window_recovery"] > max(sm4["part3"]["random_recoveries"])
    assert all(sm4["part2"]["beats_control"].values())
    # "near the 0.25 of an even spread": within the frozen band around it
    assert s4.SHARE_BAND[0] <= sm4["part1"]["share"] <= s4.SHARE_BAND[1]
    # the post hoc caveat stays beside the verdict, labelled
    assert "**Read with the verdict (post hoc):**" in page
    assert ev4(100)["boxed_rate"] < 0.5 < ev2(0, 100, "gsm8k")["boxed_rate"]
    assert ev4(100)["set"] == "gsm8k" and ev4(100)["boxed_rate"] < 0.230
    assert "put under 0.230 of its greedy step-100 GSM8K answers in a" in page
    # session 5 settles it: a boxed retrain, every predicted item held, the
    # same "no shift" and a first-half window
    sm5 = j(S5)
    assert sm5["verdict"] == "session 4's answer holds on a boxed model"
    assert sm5["items_held"] == len(sm5["items"]) == 5
    assert sm5["boxed"]["100"] >= 0.5
    assert sm5["part2"]["reading"] == "no shift"
    assert max(sm5["part3"]["best_window"]) < s4.SECOND_HALF  # all of it
    l5 = sm5["part2"]["l90"]
    assert (
        f"(GSM8K {directed(sm5['gsm8k']['step100'], '{:.3f}', 'down')}), and the reading held,"
        f" {sm5['items_held']} of {len(sm5['items'])} items: no shift"
        f" ({l5['base']} to {l5['trained']})"
    ) in page
    assert "half the gain from 2 first-half layers" in page
    # the speed paragraph: the update is most of a nanoserve step
    il = j(S1)["inloop"]
    assert il["train_s_mean"]["nanoserve"] > il["rollout_s_mean"]["nanoserve"]
    assert set(j(D3)["session2"]) == {"seed0", "seed1", "seed2"}


def test_the_replication_section_says_what_d_p_1_found():
    page = " ".join(_page().split())
    sm = j(P1)
    assert sm["verdict"] == "short of SimpleRL-Zoo's Qwen2.5-0.5B row"
    assert "fell short of its scores, as predicted:" in page
    frozen = " ".join((ROOT / "docs/rl_dp1_t4.md").read_text().split())
    assert "This is the predicted verdict" in frozen
    # "still rose", each past the top of the base's interval
    for name in ("gsm8k", "math500"):
        top = sm["means"][f"0/{name}"]["ci95"][1]
        assert sm["means"][f"100/{name}"]["mean"] > top
    # "within each other's intervals": the two runs' base scores
    for name in ("gsm8k", "math500"):
        here, there = sm["means"][f"0/{name}"], j(S1)["base"][name]
        assert _acc(0, name, "0") == there["accuracy"] != here["mean"]
        assert here["ci95"][0] <= there["accuracy"] <= here["ci95"][1]
        assert there["ci95"][0] <= here["mean"] <= there["ci95"][1]
    for seed in SEEDS:
        a = cfg1(seed)
        # its data file and prompt; session 2 used neither
        assert a["train_set"] and a["prompt"] == "simple"
        assert a["prompts"] * 16 == 1024  # "a sixteenth of the paper's"
        assert a["eval_tokens"] == a["max_tokens"] == 512
    assert "1,024 prompts" in frozen
    assert "prompt" not in {k for k, v in j(C2)["args"].items() if v == "simple"}


def test_one_page():
    words = len(re.findall(r"\S+", _page()))
    assert words <= WORDS_MAX, words


def test_the_readme_links_the_page():
    assert "[docs/rl_report.md](docs/rl_report.md)" in (ROOT / "README.md").read_text()
