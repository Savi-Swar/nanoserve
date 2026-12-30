"""RL session 1's outcome (Kaggle 2xT4, 2026-12-24): the code and data it was
scored with, and every figure the doc's outcome section and the README row
state, recomputed from the committed files."""

from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import re
import statistics
import subprocess
from datetime import datetime

import pytest

from bench import rl_s1_summary as s
from tests.test_readme_numbers import directed

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results/rl_s1_t4"
SESSION = OUT / "session"
DOC = ROOT / "docs/rl_s1_t4.md"
CLEARED = "4db1d7e04078aa800449ba68d19cfaaacd082ad9"


def _summary() -> dict:
    return json.loads((OUT / "summary.json").read_text())


def _jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _outcome() -> str:
    raw = DOC.read_text()
    return " ".join(raw[raw.index("## The outcome (2026-12-24)") :].split())


def _readme_row() -> str:
    for line in (ROOT / "README.md").read_text().splitlines():
        if line.startswith("| RL rollouts inside a GRPO loop"):
            return line
    raise AssertionError("README row missing")


def _sha(p: pathlib.Path, n: int | None = None) -> str:
    b = p.read_bytes()
    return hashlib.sha256(b if n is None else b[:n]).hexdigest()


def _steps(backend: str) -> list[dict]:
    rs = _jsonl(SESSION / "inloop/steps.jsonl")
    return [r for r in rs if r["extra"]["backend"] == backend and r["step"] >= 1]


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs)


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


def test_the_cleared_code_and_doc():
    """The scorer and kernel are the bytes Verifier 2 cleared at 4db1d7e0, and
    so is the trainer code the session ran, read at that commit (rl/ has moved
    on since); the doc as cleared stays a byte prefix."""
    want = {
        "bench/rl_s1_summary.py": "2feebd4ab07f2206460936a88495f305597ba15f1ad9f3efda8ead751c7f10a8",
        "scripts/kaggle_rl_s1.py": "b430f2e28d314d5ff2419977cd63ced52bbf3e34dc5b9ad4228ccd298868ae4e",
        "rl/train.py": "65805f2313491fb83b4792f4f26395564dec392d023010915a76a7b49581ea5b",
        "rl/run.py": "146e43e292de94a871c20ad8f2bb2c70385088de75d64041f20fb55b5084fb2e",
        "rl/rollout.py": "5cfa474ca0f1383b24b3f3f2de73b93f7efaefb9f9631a839c4f3e0990a85481",
        "rl/sync.py": "335c56da5953982e6eb41406cd55f4e130acf7bdd22a59ab0345ec4bea710f07",
    }
    for path in ("bench/rl_s1_summary.py", "scripts/kaggle_rl_s1.py"):
        assert _sha(ROOT / path) == want[path], path
    assert _sha(DOC, 11200) == (
        "d878ce0fbe448ff55bd2bbf0465e206c07a01492d6caa95b9984fced9ba158c2"
    )
    if _git_sha(f"{CLEARED}:rl/train.py") is None:
        pytest.skip("no git history (an export or a shallow checkout)")
    for path, sha in want.items():
        assert _git_sha(f"{CLEARED}:{path}") == sha, path


def test_the_session_ran_the_cleared_head_to_the_end():
    setup = json.loads((SESSION / "setup.result.json").read_text())
    assert setup["sha"] == setup["sha_pinned"] == CLEARED and setup["dirty"] == ""
    assert setup["gpu"] == "Tesla T4" and setup["gpus"] == "2"
    tests = json.loads((SESSION / "tests.result.json").read_text())
    assert tests["ok"] and tests["rc"] == 0 and tests["failed"] == []
    assert tests["last"].startswith("118 passed")
    for part in ("base", "bench", "inloop"):
        assert json.loads((SESSION / f"{part}.result.json").read_text())["rc"] == 0
    calib = json.loads((SESSION / "calib.result.json").read_text())
    assert all(r["rc"] == 0 and r["steps"] == 30 for r in calib["runs"].values())
    ev = json.loads((SESSION / "kernel.log").read_text())
    text = "".join(e["data"] for e in ev)
    assert "ALL DONE in 164.9 min" in text
    assert "HARD STOP" not in text.upper().replace("_", " ")
    span = ev[-1]["time"] - ev[0]["time"]
    assert f"{span / 3600:.2f}" == "2.75"
    out = _outcome()
    assert "2.75 session hours" in out
    assert f"from {ev[0]['time']:.1f} s to {ev[-1]['time']:,.1f} s" in out
    assert "the tests passed (118)" in out


def test_the_committed_summary_is_the_scorers_output():
    assert s.score(s.load_dir(str(SESSION))) == _summary()


def test_the_outcome_table_states_the_scored_figures():
    sm, out = _summary(), _outcome()
    assert sm["verdict"] == "nanoserve speeds up the loop"
    assert sm["items_held"] == 7 and all(sm["items"].values())
    assert 'Verdict: "nanoserve speeds up the loop."** All seven items hold.' in out
    g, m = sm["base"]["gsm8k"], sm["base"]["math500"]
    assert (
        f"{g['accuracy']:.3f} (95% CI {g['ci95'][0]:.3f} to {g['ci95'][1]:.3f})"
        f" on {g['n']:,} problems" in out
    )
    assert (
        f"{m['accuracy']:.3f} (95% CI {m['ci95'][0]:.3f} to {m['ci95'][1]:.3f})"
        f" on {m['n']} problems" in out
    )
    b = sm["bench"]
    assert (
        f"median R {b['ratio_median']:.2f}, from {min(b['ratio_by_round']):.2f}"
        f" to {max(b['ratio_by_round']):.2f} per round" in out
    )
    assert b["rounds"] == 6
    ns, hf = b["nanoserve_tok_s"], b["hf_tok_s"]
    assert ns[0] > hf[1]  # ranges apart
    assert (
        f"nanoserve's batches ran {ns[0]:,.0f} to {ns[1]:,.0f} tok/s and HF's"
        f" {hf[0]:,.0f} to {hf[1]:,.0f}" in out
    )
    o = b["order_medians"]
    assert f"The order medians are {o[0]:.2f} and {o[1]:.2f}" in out
    lp = b["len_per_row"]
    assert (
        f"length ratio {b['len_ratio']:.3f} (HF {lp['hf']:.1f} tokens a row,"
        f" nanoserve {lp['nanoserve']:.1f})" in out
    )
    acc = b["accuracy"]
    assert f"accuracy {acc['hf']:.3f} (HF) and {acc['nanoserve']:.3f}" in out
    i = sm["inloop"]
    assert (
        f"step ratio {i['step_ratio']:.2f} ({i['step_s_mean']['hf']:.1f} s on HF"
        f" steps, {i['step_s_mean']['nanoserve']:.1f} s on nanoserve steps)" in out
    )
    r = i["rollout_s_mean"]
    assert (
        f"rollout ratio {i['rollout_ratio']:.2f} ({r['hf']:.1f} s and"
        f" {r['nanoserve']:.1f} s)" in out
    )
    assert f"{i['sync_s_median']:.2f} s, {100 * i['sync_share']:.1f}%" in out
    assert i["steps"] == 24 and i["schedule_ok"]
    assert "24 bench records, 24 steps" in out
    assert len(_jsonl(SESSION / "bench/bench.jsonl")) == 24


def test_the_reading_figures():
    sm, out = _summary(), _outcome()
    i = sm["inloop"]
    t, r = i["train_s_mean"], i["rollout_s_mean"]
    assert (
        f"A nanoserve step spent {t['nanoserve']:.1f} s on its update and"
        f" {r['nanoserve']:.1f} s on its rollout. An HF step spent"
        f" {t['hf']:.1f} s and {r['hf']:.1f} s." in out
    )
    assert f"a {i['rollout_ratio']:.2f}x faster rollout gives a" in out
    gh = i["gpu_hours_per_step"]
    assert f"{gh['nanoserve']:.3f} h on nanoserve and {gh['hf']:.3f} h on HF" in out
    assert f"The {t['hf'] - t['nanoserve']:.1f} s gap in update time" in out
    ns, hf = _steps("main"), _steps("hf")
    rows_ns = _mean(x["rows_trained"] for x in ns)
    rows_hf = _mean(x["rows_trained"] for x in hf)
    assert f"{rows_hf:.1f} a step against {rows_ns:.1f}" in out
    per_ns = sum(x["train_s"] for x in ns) / sum(x["rows_trained"] for x in ns)
    per_hf = sum(x["train_s"] for x in hf) / sum(x["rows_trained"] for x in hf)
    assert (
        f"Update time per trained row was {per_hf:.3f} s on HF steps and"
        f" {per_ns:.3f} s on nanoserve steps. Each figure is the arm's total"
        " update time over its total rows trained, across steps 1-23." in out
    )
    group = json.loads((SESSION / "inloop/config.json").read_text())["cfg"]["group"]
    assert all(x["rows_trained"] == group * x["groups_learning"] for x in ns + hf)
    assert f"A step trains the {group} rows of every group whose rewards differ" in out
    block = json.loads((SESSION / "inloop/config.json").read_text())["args"]["block"]
    assert f"The backend alternates in blocks of {block} steps" in out
    assert "The session doesn't separate the policy's state from the backend." in out
    assert "**The 3.6 s gap in update time goes with rows trained.**" in out
    assert "not the backend" not in out and "follows the policy" not in out
    assert abs(per_ns - per_hf) / per_ns < 0.02
    len_ns = _mean(x["completion_len_mean"] for x in ns)
    len_hf = _mean(x["completion_len_mean"] for x in hf)
    lp = sm["bench"]["len_per_row"]
    assert (
        f"{len_hf:.1f} tokens on HF steps and {len_ns:.1f} on nanoserve steps,"
        f" against {lp['hf']:.1f} and {lp['nanoserve']:.1f} in the bench" in out
    )
    assert (
        f"The rollout ratio in the loop ({i['rollout_ratio']:.2f}) is below the"
        f" bench's ({sm['bench']['ratio_median']:.2f})" in out
    )


def test_the_power_cap_and_memory_figures():
    out = _outcome()
    res = json.loads((SESSION / "bench.result.json").read_text())

    def t(x: str) -> datetime:
        return datetime.strptime(x.strip(), "%Y/%m/%d %H:%M:%S.%f")

    a, z = t(res["smi_start"]), t(res["smi_end"])
    with (SESSION / "gpu.csv").open() as f:
        rows = [[c.strip() for c in r] for r in csv.reader(f) if len(r) >= 8]
    w = [r for r in rows if r[1] == "1" and a <= t(r[0]) <= z]
    capped = sum(int(r[6], 16) & 0x4 != 0 for r in w)  # SW power cap
    clock = statistics.median(float(r[2]) for r in w)
    power = statistics.median(float(r[4]) for r in w)
    assert (
        f"reported the software power cap in {capped:,} of {len(w):,}"
        " one-second samples" in out
    )
    limits = re.findall(r"/\s+(\d+)W \|", (SESSION / "nvidia-smi.log").read_text())
    assert len(limits) == 2 and len(set(limits)) == 1
    assert (
        f"The median clock was {clock:.0f} MHz, at a median {power:.1f} W of the"
        f" {limits[0]} W power limit nvidia-smi.log shows." in out
    )
    assert "Over the whole bench part, model loading and warm-up included," in out
    recs = _jsonl(SESSION / "bench/bench.jsonl")
    reserved = {r["mem"]["max_reserved_gb"] for r in recs}
    assert len(reserved) == 1
    assert f"Peak reserved memory was {reserved.pop():.2f} GB" in out
    ns = [r["mem"]["max_allocated_gb"] for r in recs if r["arm"] == "nanoserve"]
    hf = [r["mem"]["max_allocated_gb"] for r in recs if r["arm"] == "hf"]
    assert f"{max(ns):.2f} GB in nanoserve batches" in out
    assert f"{min(hf):.2f} to {max(hf):.2f} GB in HF batches" in out


def test_the_calibration_table_and_pick():
    sm, out = _summary(), _outcome()
    c = sm["calib"]
    assert c["pick"] == "3e-6" and not c["fallback"]
    for lr, run in c["runs"].items():
        assert run["complete"] and not run["collapsed"]
        assert (
            f"| {lr} | {run['reward']:.3f} | {run['best5']:.3f} | {run['len']:.1f} | no |"
            in out
        )
    gap = c["runs"]["3e-6"]["reward"] - c["runs"]["1e-6"]["reward"]
    assert gap > s.CALIB_TIE
    assert f"It beats 1e-6 by {gap:.3f}, more than 0.01. Session 2 uses 3e-6." in out
    runs = {lr: _jsonl(SESSION / f"calib_{lr}/steps.jsonl") for lr in c["runs"]}
    first = {round(v[0]["reward_mean"], 2) for v in runs.values()}
    assert first == {0.17}
    assert "raised training reward from 0.17 at step 0" in out
    hi = runs["1e-5"]
    assert (
        f"reward fell to {hi[1]['reward_mean']:.2f} at step 1, with a mean length"
        f" of {hi[1]['completion_len_mean']:.0f} tokens" in out
    )
    assert hi[2]["reward_mean"] > hi[0]["reward_mean"]  # recovered at step 2
    mid = runs["3e-6"]
    assert (
        f"the mean length fell to {mid[13]['completion_len_mean']:.0f} at step 13"
        f" and rose to {mid[29]['completion_len_mean']:.0f} at step 29" in out
    )
    assert min(x["completion_len_mean"] for x in mid) == mid[13]["completion_len_mean"]
    g = sm["base"]["gsm8k"]["accuracy"]
    assert f"greedy held-out GSM8K accuracy ({g:.3f})" in out


def test_the_readme_row():
    sm, row = _summary(), " ".join(_readme_row().split())
    b, i = sm["bench"], sm["inloop"]

    def down(v):  # our speedups round down in README.md
        return directed(v, "{:.2f}", "down")

    assert (
        f"**{down(b['ratio_median'])}x Hugging Face generate's rollout tok/s**" in row
    )
    assert (
        f"{down(min(b['ratio_by_round']))}x to {down(max(b['ratio_by_round']))}x per round"
        in row
    )
    assert f"**{down(i['step_ratio'])}x faster GRPO steps**" in row
    assert "every nanoserve batch faster than every HF batch, in both orders" in row
    assert "(docs/rl_s1_t4.md)" in row
