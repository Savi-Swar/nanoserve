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
from tests.test_readme_numbers import readme_numbers

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs/rl_report.md"
S2 = "results/rl_s2_t4/summary.json"
S4 = "results/rl_s4_t4/summary.json"
S5 = "results/rl_s5_t4/summary.json"
S1 = "results/rl_s1_t4/summary.json"
D3 = "results/rl_dp3_systems/systems.json"
C2 = "results/rl_s2_t4/seed0/train/config.json"
SEEDS = (0, 1, 2)
STEPS = ("0", "25", "50", "75", "100")
TABLE_HEAD = "| Step | GSM8K, seeds 0 / 1 / 2 |"
WORDS_MAX = 800  # one page

LABEL = "a seed's or a step's name in the table, not a measurement"

# token -> its meanings: ("expr", python over committed files, format) or
# ("literal", why it is not a measurement)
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
    "10": [("expr", f"len(j('{S4}')['items'])", "{:d}")],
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
    "99": [("expr", f"j('{D3}')['session2']['seed0']['sync_s']['n']", "{:d}")],
    "100": [
        ("expr", f"j('{C2}')['cfg']['steps']", "{:d}"),
        ("literal", LABEL, ""),
    ],
    "291": [("expr", f"j('{S4}')['part3']['n']", "{:d}")],
    "500": [("expr", "ev2(0, 100, 'math500')['n']", "{:d}")],
    "512": [("expr", f"j('{C2}')['cfg']['max_tokens']", "{:d}")],
    "1,319": [("expr", "ev2(0, 100, 'gsm8k')['n']", "{:,}")],
    "0.026": [
        (
            "expr",
            "min(ev2(n, 100, 'gsm8k')['ci95'][1] - ev2(n, 100, 'gsm8k')['ci95'][0]"
            " for n in (0, 1, 2)) / 2",
            "{:.3f}",
        )
    ],
    "0.406": [("expr", f"j('{S1}')['base']['gsm8k']['ci95'][1]", "{:.3f}")],
    "0.135": [("expr", f"100 * max(j('{S4}')['part1']['rel'])", "{:.3f}")],
    "0.292": [("expr", f"j('{S4}')['part1']['share']", "{:.3f}")],
    "0.25": [
        ("expr", f"len(j('{S4}')['part1']['top_quarter']) / s4.N_LAYERS", "{:.2f}")
    ],
    "0.534": [("expr", f"j('{S4}')['part3']['best_window_recovery']", "{:.3f}")],
    "0.377": [("expr", f"min(j('{S4}')['part3']['random_recoveries'])", "{:.3f}")],
    "0.477": [("expr", f"max(j('{S4}')['part3']['random_recoveries'])", "{:.3f}")],
    "0.230": [("expr", "ev4(100)['boxed_rate']", "{:.3f}")],
    "0.961": [("expr", "ev2(0, 100, 'gsm8k')['boxed_rate']", "{:.3f}")],
    "0.529": [
        ("expr", f"j('{S4}')['gsm8k']['step100']", "{:.3f}"),
        ("expr", f"j('{S2}')['gsm8k_step100_mean']", "{:.3f}"),
    ],
    "0.967": [("expr", f"j('{S5}')['boxed']['100']", "{:.3f}")],
    "0.519": [("expr", f"j('{S5}')['gsm8k']['step100']", "{:.3f}")],
    "0.527": [("expr", "ev2(0, 100, 'gsm8k')['accuracy']", "{:.3f}")],
    "1.86": [("expr", f"j('{S1}')['bench']['ratio_median']", "{:.2f}")],
    "1.71": [("expr", f"min(j('{S1}')['bench']['ratio_by_round'])", "{:.2f}")],
    "1.91": [("expr", f"max(j('{S1}')['bench']['ratio_by_round'])", "{:.2f}")],
    "1.74": [("expr", f"j('{S1}')['inloop']['rollout_ratio']", "{:.2f}")],
    "1.34": [("expr", f"j('{S1}')['inloop']['step_ratio']", "{:.2f}")],
    "73.0": [("expr", f"j('{S1}')['inloop']['step_s_mean']['nanoserve']", "{:.1f}")],
    "97.9": [("expr", f"j('{S1}')['inloop']['step_s_mean']['hf']", "{:.1f}")],
    "0.29": [("expr", f"j('{S1}')['inloop']['sync_s_median']", "{:.2f}")],
    "0.4": [("expr", f"100 * j('{S1}')['inloop']['sync_share']", "{:.1f}")],
    "0.289": [
        (
            "expr",
            f"min(r['sync_s']['median'] for r in j('{D3}')['session2'].values())",
            "{:.3f}",
        )
    ],
    "0.290": [
        (
            "expr",
            f"max(r['sync_s']['median'] for r in j('{D3}')['session2'].values())",
            "{:.3f}",
        )
    ],
    "0.59": [
        (
            "expr",
            "100 * max(r['sync_share_step_max'] for r in"
            f" j('{D3}')['session2'].values())",
            "{:.2f}",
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


def ev4(step: int) -> dict:
    (e,) = [
        e for e in _jsonl("results/rl_s4_t4/train/evals.jsonl") if e["step"] == step
    ]
    return e


def evaluate(expr: str):
    env = {"j": j, "ev2": ev2, "ev4": ev4, "s4": s4}
    builtins = {"min": min, "max": max, "len": len, "sum": sum}
    return eval(expr, {"__builtins__": builtins, **env})  # noqa: S307 (committed)


def _page() -> str:
    return PAGE.read_text()


def _table_rows() -> list[str]:
    lines = _page().splitlines()
    i = lines.index(next(x for x in lines if x.startswith(TABLE_HEAD)))
    rows = []
    for x in lines[i + 2 :]:
        if not x.startswith("|"):
            break
        rows.append(x)
    return rows


def _without_table() -> str:
    page = _page()
    for row in [next(x for x in page.splitlines() if x.startswith(TABLE_HEAD))]:
        page = page.replace(row, "")
    for row in _table_rows():
        page = page.replace(row, "")
    return page


def _acc(n: int, name: str, step: str) -> float:
    return j(S2)["seeds"][n]["accuracy"][name][step]


def _mean(name: str, step: str) -> float:
    return sum(_acc(n, name, step) for n in SEEDS) / len(SEEDS)


def test_the_accuracy_table_is_session_2s():
    want = []
    for step in STEPS:
        g = " / ".join(f"{_acc(n, 'gsm8k', step):.3f}" for n in SEEDS)
        m = " / ".join(f"{_acc(n, 'math500', step):.3f}" for n in SEEDS)
        want.append(
            f"| {step} | {g} | {_mean('gsm8k', step):.3f} | {m} |"
            f" {_mean('math500', step):.3f} |"
        )
    assert _table_rows() == want
    # the steps are session 2's evaluation points
    assert j(C2)["args"]["eval_at"] == ",".join(STEPS)


def test_every_number_is_mapped():
    found = readme_numbers(_without_table())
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
        assert fmt.format(evaluate(what)) == token, what


def test_the_prose_says_what_the_numbers_show():
    page = " ".join(_page().split())
    # every seed ends above the top of the base's interval
    top = j(S1)["base"]["gsm8k"]["ci95"][1]
    assert all(_acc(n, "gsm8k", "100") > top for n in SEEDS)
    assert f"Every seed ends above {top:.3f}, the top of the base model's 95%" in page
    # most of the gain comes in the first 25 steps
    d25 = _mean("gsm8k", "25") - _mean("gsm8k", "0")
    assert d25 > 5 * (_mean("gsm8k", "100") - _mean("gsm8k", "25"))
    # MATH-500 rose; session 2 trained on GSM8K prompts only
    assert _mean("math500", "100") > _mean("math500", "0")
    # session 4's verdict and its two failed items
    sm4 = j(S4)
    assert sm4["verdict"] == "mixed" and sm4["part2"]["reading"] == "no shift"
    assert '"mixed": 8 of the 10 predicted items held.' in page
    assert sm4["part3"]["best_window_start"] < s4.N_LAYERS // 2
    assert "adjacent layers in the first half" in page
    assert not sm4["items"]["8"] and not sm4["items"]["9"]
    assert sm4["part3"]["best_window_recovery"] > max(sm4["part3"]["random_recoveries"])
    assert all(sm4["part2"]["beats_control"].values())
    # "near the 0.25 of an even spread": within the frozen band around it
    assert s4.SHARE_BAND[0] <= sm4["part1"]["share"] <= s4.SHARE_BAND[1]
    # the post hoc caveat stays beside the verdict, labelled
    assert "**Read with the verdict (post hoc):**" in page
    assert ev4(100)["boxed_rate"] < 0.5 < ev2(0, 100, "gsm8k")["boxed_rate"]
    # session 5 settles it: a boxed retrain, every predicted item held, the
    # same "no shift" and a first-half window
    sm5 = j(S5)
    assert sm5["verdict"] == "session 4's answer holds on a boxed model"
    assert sm5["items_held"] == len(sm5["items"]) == 5
    assert sm5["boxed"]["100"] >= 0.5
    assert sm5["part2"]["reading"] == "no shift"
    assert sm5["part3"]["best_window_start"] < s4.N_LAYERS // 2
    l5 = sm5["part2"]["l90"]
    assert (
        f"(GSM8K {sm5['gsm8k']['step100']:.3f}), and the reading held,"
        f" {sm5['items_held']} of {len(sm5['items'])} items: no shift"
        f" ({l5['base']} to {l5['trained']})"
    ) in page
    assert "half the gain from 2 first-half layers" in page
    # the speed paragraph: the update is most of a nanoserve step
    il = j(S1)["inloop"]
    assert il["train_s_mean"]["nanoserve"] > il["rollout_s_mean"]["nanoserve"]
    assert j(D3)["first_step"] == 1
    assert all(r["sync_s"]["n"] == 99 for r in j(D3)["session2"].values())


def test_the_replication_section_waits_for_d_p_1():
    """D-P-1 runs after the 2027-01-02 reset; until its outcome exists the
    page says so and cites none of its figures (D-P-4's finish line is the
    page merged after D-P-1 to D-P-3)."""
    page = " ".join(_page().split())
    assert "**Against the published row.** Not run yet." in page
    from bench.rl_s2_summary import SIMPLERL_ZOO

    for before, after in SIMPLERL_ZOO.values():
        for x in (before, after):
            assert f"{100 * x:.1f}" not in page and f"{x:.3f}" not in page


def test_one_page():
    words = len(re.findall(r"\S+", _page()))
    assert words <= WORDS_MAX, words
