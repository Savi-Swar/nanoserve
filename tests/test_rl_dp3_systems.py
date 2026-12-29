"""D-P-3: every number in docs/rl_dp3_systems.md comes from the committed logs
through bench/rl_dp3_summary.py, and each sentence's claim holds on them."""

from __future__ import annotations

import json
import re

from bench import rl_dp3_summary as m

DOC = (m.ROOT / m.DOC).read_text()
DATA = json.loads((m.ROOT / m.OUT).read_text())
RUNS = [DATA["session1_nanoserve"]] + [DATA["session2"][f"seed{k}"] for k in m.SEEDS]
SEEDS = [DATA["session2"][f"seed{k}"] for k in m.SEEDS]


def _prose() -> str:
    a = DOC.index(m.BEGIN)
    b = DOC.index(m.END) + len(m.END)
    return " ".join((DOC[:a] + DOC[b:]).split())


def _numbers(text: str) -> set[str]:
    text = re.sub(r"`[^`]*`", "", text)
    return {t.rstrip(".,") for t in re.findall(r"\d[\d,.]*(?:e-\d+)?%?x?", text)}


def test_the_json_is_the_logs():
    assert m.compute() == DATA
    for rel, sha in DATA["sources"].items():
        assert m._sha(rel) == sha, rel


def test_the_table_is_rendered_from_the_json():
    assert m.doc_block(DOC) == m.table(DATA)
    assert m.main(["--check"]) == 0


def test_check_fails_when_the_doc_table_differs(monkeypatch):
    monkeypatch.setattr(m, "table", lambda data: "| a different table |")
    assert m.main(["--check"]) == 1


def test_check_fails_when_the_json_differs(monkeypatch):
    real = m.compute
    monkeypatch.setattr(m, "compute", lambda: {**real(), "first_step": 2})
    monkeypatch.setattr(m, "table", lambda data: m.doc_block(DOC))
    assert m.main(["--check"]) == 1


def test_session_1_figures_quoted_from_its_summary():
    r = DATA["session1_ratios"]
    p = _prose()
    assert f"rollouts were {r['rollout_inloop']:.2f}x faster" in p
    assert f"steps {r['step_inloop']:.2f}x faster" in p
    assert f"({r['rollout_bench']:.2f}x faster rollouts in the separate bench)" in p
    assert f"the weight sync took {r['sync_s_median_all_steps']:.3f} s" in p
    assert f"{100 * r['sync_share']:.2f}% of a step" in p


def test_the_sync_sentence():
    p = _prose()
    s1 = DATA["session1_nanoserve"]["sync_s"]["median"]
    assert all(abs(f["sync_s"]["median"] - s1) <= 0.001 for f in SEEDS)
    shares = [f["sync_share"] for f in SEEDS]
    assert (
        f"{100 * min(shares):.2f}% to {100 * max(shares):.2f}% of the median step" in p
    )
    worst = max(f["sync_share_step_max"] for f in SEEDS)
    assert worst <= 0.0059  # "no more than 0.59%", not rounded up
    assert "In steps 1 to 99, no step's sync took more than 0.59% of that step" in p
    assert m.FIRST_STEP == 1 and all(f["steps"] == 99 for f in SEEDS)
    assert all(f["steps"] == 99 for f in SEEDS)


def test_the_rate_sentence():
    p = _prose()
    rs = [f["len_tok_s_corr"] for f in RUNS]
    assert f"r from {min(rs):.2f} to {max(rs):.2f}" in p
    by_len = sorted(m.SEEDS, key=lambda k: SEEDS[k]["completion_len"]["median"])
    by_rate = sorted(m.SEEDS, key=lambda k: SEEDS[k]["rollout_tok_s"]["median"])
    assert by_len == by_rate == [1, 0, 2]
    assert "seed 1 writes the shortest completions and has the lowest rate, seed 2" in p
    rr = [f["len_rollout_s_corr"] for f in RUNS]
    assert (
        f"its r against the mean completion length is {min(rr):.2f} to {max(rr):.2f}"
        in p
    )
    s1, s2 = SEEDS[1], SEEDS[2]
    t1, t2 = s1["rollout_s"]["median"], s2["rollout_s"]["median"]
    n1, n2 = s1["completion_len"]["median"], s2["completion_len"]["median"]
    assert (
        f"seed 2's median rollout ({t2:.1f} s, median length {n2:.0f}) takes "
        f"{100 * (t2 / t1 - 1):.1f}% longer than seed 1's ({t1:.1f} s, median length "
        f"{n1:.0f}) for completions {100 * (n2 / n1 - 1):.1f}% longer" in p
    )
    assert t2 / t1 < n2 / n1  # "rises with length too, but less"


def test_the_method_counts():
    p = _prose()
    s1 = DATA["session1_nanoserve"]
    assert f"Session 1 has {s1['steps']} such steps" in p
    assert f"each session 2 seed has {SEEDS[0]['steps']}" in p
    # "the steps that trained at least one row; here that is every one"
    assert all(f["sync_s"]["n"] == f["steps"] for f in RUNS)


def test_the_settings_match_the_configs():
    c1 = json.load(open(m.ROOT / "results/rl_s1_t4/session/inloop/config.json"))["cfg"]
    for k in m.SEEDS:
        c2 = json.load(open(m.ROOT / f"results/rl_s2_t4/seed{k}/train/config.json"))
        c2 = c2["cfg"]
        for key in ("prompts", "group", "max_tokens", "temperature"):
            assert c1[key] == c2[key], key
        assert (c1["lr"], c2["lr"], c1["steps"], c2["steps"]) == (1e-6, 3e-6, 24, 100)
    p = _prose()
    assert (
        f"{c1['prompts']} prompts × {c1['group']} completions per step, up to "
        f"{c1['max_tokens']} tokens, at temperature {c1['temperature']:g}" in p
    )


def test_no_number_in_the_prose_without_a_source():
    expected = {
        # quoted and derived figures, each checked above
        "1.74x", "1.34x", "1.86x", "0.289", "0.40%", "0.43%", "0.59%", "0.001",
        "0.91", "0.99", "11", "99", "64", "8", "512", "3e-6", "1e-6", "100", "24",
        "0.81", "0.96", "30.5", "280", "10.4%", "27.6", "208", "34.5%",
        # names: session 1/2, seed 0/1/2, D-P-3, Qwen2.5-0.5B, 2xT4, sha256
        "0", "1", "2", "3", "4", "2.5", "0.5", "2x", "256",
    }  # fmt: skip
    assert _numbers(_prose()) == expected
