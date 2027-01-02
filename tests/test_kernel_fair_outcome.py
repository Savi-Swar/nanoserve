"""The outcome of the kernel's fair-baseline session (results/kernel_fair_t4):
the committed summary is the frozen scorer's output on the committed times, and
every figure in the README row, docs/kernel.md's table and the outcome section
follows from it."""

from __future__ import annotations

import json
import math
import re
import statistics
from pathlib import Path

import pytest

from bench import kernel_fair_summary as ks

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "results" / "kernel_fair_t4"
PIN = "ef0c25a97816185f5a871815b986af6458d5bf75"
S = json.loads((D / "summary.json").read_text())
ROWS = {r["batch"]: r for r in S["rows"]}
PASSES = ("forward", "reverse")
RAW = {p: json.loads((D / f"{p}.json").read_text()) for p in PASSES}


def flat(name: str) -> str:
    return " ".join((ROOT / name).read_text().split())


def outcome() -> str:
    text = (ROOT / "docs/kernel_fair_t4.md").read_text()
    return " ".join(text.partition("\n## Outcome, 2027-01-02")[2].split())


def speedups(batch: int, baseline: str = "fair") -> list[float]:
    return [ROWS[batch][baseline]["passes"][p]["speedup"] for p in PASSES]


def down(x: float, n: int = 2) -> str:
    return f"{math.floor(x * 10**n) / 10**n:.{n}f}x"


def up(x: float, n: int = 2) -> str:
    return f"{math.ceil(x * 10**n) / 10**n:.{n}f}x"


def span(xs: list[float], n: int = 2) -> str:
    return f"{down(min(xs), n)} to {down(max(xs), n)}"


def times(p: str, batch: int, arm: str) -> list[float]:
    (cell,) = [c for c in RAW[p]["cells"] if c["batch"] == batch]
    return cell["ms"][arm]


def test_the_summary_is_the_frozen_scorers(tmp_path):
    out = tmp_path / "s.json"
    ks.main([str(D), "--pinned", PIN, "--out", str(out)])
    assert json.loads(out.read_text()) == S
    assert S["valid"] and S["sha"] == PIN


def test_the_claim_and_the_items():
    c = S["claim"]
    assert (c["kind"], c["faster_at"], c["slower_at"], c["level_at"]) == (
        "mixed",
        [4],
        [32],
        [1, 8, 16],
    )
    assert list(S["items"].values()) == [True, True, False, True, False, True]
    text = outcome()
    assert text.startswith(f": mixed, {S['items_held']} of 6 predictions held")
    for i, held in enumerate(S["items"].values(), 1):
        part = text.partition(f" {i}. **")[2].partition("**")[0]
        assert part.endswith(": held." if held else ": missed."), (i, part)


def test_every_statement_of_the_claim_matches_it():
    fast = down(min(speedups(4)))
    slow = [1 / x for x in speedups(32)]
    lead = f"{up(min(slow))} to {up(max(slow))} faster"
    assert (fast, lead) == ("1.49x", "1.35x to 1.87x faster")
    readme = flat("README.md")
    assert (
        f"against PyTorch SDPA with nothing copied: **{fast} faster at batch 4**, level "
        f"at batch 1, 8 and 16, and slower at batch 32, where PyTorch is {lead} |"
    ) in readme
    assert (
        f"it is {fast} faster at batch 4, level at batch 1, 8 and 16, and at batch 32 "
        f"PyTorch is {lead}"
    ) in readme
    assert (
        f"faster at batch 4 ({fast} in the worse pass), level at 1, 8 and 16, and "
        f"slower at 32, where PyTorch is {lead}."
    ) in outcome()
    w = flat("docs/writeup.md")
    assert (
        f"the contiguous kernel is {fast} faster at batch 4, level at 1, 8 and 16, and "
        "PyTorch is faster at 32."
    ) in w
    assert (
        f"the contiguous kernel is {fast} over PyTorch SDPA with nothing copied at "
        "batch 4, level at batch 1, 8 and 16, and behind it at batch 32."
    ) in w


@pytest.mark.parametrize("batch", sorted(ROWS))
def test_the_table_in_kernel_md(batch):
    r = ROWS[batch]
    words = {
        "kernel": "kernel faster",
        "level": "level",
        "pytorch": "PyTorch faster",
    }

    def ms(arm):
        return " / ".join(f"{x:.3f}" for x in r["median_ms"][arm]) + " ms"

    def x(baseline):
        return " / ".join(down(v) for v in speedups(batch, baseline))

    line = (
        f"| {batch} | {ms('kernel')} | {ms(r['fair']['baseline'])} | {x('fair')} | "
        f"{words[r['fair']['verdict']]} | {ms('repeat_sdpa')} | {x('repeat_sdpa')} |"
    )
    assert line in (ROOT / "docs/kernel.md").read_text().splitlines()


def test_the_figures_of_the_missed_and_held_items():
    text, doc = outcome(), flat("docs/kernel.md")
    b1, b32 = speedups(1, "repeat_sdpa"), speedups(32, "repeat_sdpa")
    assert f"Batch 1 is {span(b1)}, far under the 3.0x predicted." in text
    assert f"Batch 32 is in its band, at {span(b32, 1)}." in text
    assert f"The kernel is {span(b1)} over `repeat_kv` + SDPA there" in doc
    assert f"At batch 32 it is {span(b32, 1)}, in line with the old 7.7x." in doc
    rep = span(speedups(32, "sdpa_repeated"))
    assert f"Over sdpa_repeated at batch 32 the kernel is {rep}." in text
    assert f"At batch 4 it is {span(speedups(4))}, over the 1.3x limit." in text
    assert f"Batch 8's medians are over it too, at {span(speedups(8))}." in text
    worst = max(
        x for d in RAW.values() for c in d["cells"] for x in c["max_abs_diff"].values()
    )
    assert worst < 0.0001 and "No arm is further than 0.0001 from" in text
    cuda = json.loads((D / "cuda.json").read_text())["kernel"]
    assert (cuda["passed"], cuda["skipped"]) == (18, 0)


def test_what_was_seen_after_the_run():
    text, doc = outcome(), flat("docs/kernel.md")
    # batch 8: one slow kernel round, then SDPA's first round and one more
    k, s = times("forward", 8, "kernel"), times("forward", 8, "sdpa_grouped")
    assert f"{max(k):.3f} ms against a median of {statistics.median(k):.3f}" in text
    assert sorted(k)[-2] < min(s) < max(k)
    k, s = times("reverse", 8, "kernel"), times("reverse", 8, "sdpa_grouped")
    assert s[0] == min(s) and sorted(k)[-2] < s[0] < max(k) < sorted(s)[1]
    assert f"at {s[0]:.3f} ms against a median of {statistics.median(s):.3f}" in text
    assert f"one kernel round took {max(k):.3f}." in text
    # batch 16: each pass has its own winner
    won = [ROWS[16]["fair"]["passes"][p]["winner"] for p in PASSES]
    assert won == ["kernel", "pytorch"]
    assert (
        "The kernel won the first and PyTorch the second, with the ranges apart each "
        "time."
    ) in text
    # batch 1: the clock rose across the cell; once settled the ranges overlap
    for p in PASSES:
        cell = RAW[p]["cells"][0]
        assert cell["batch"] == 1
        mhz = [
            int(re.search(r"(\d+) MHz", cell[k])[1])
            for k in ("smi_before", "smi_after")
        ]
        assert f"from {mhz[0]} to {mhz[1]:,} MHz across the cell" in text
        assert (
            f"The GPU clock read {mhz[0]} MHz before that cell and {mhz[1]:,} MHz after "
            "it."
        ) in doc
        r = times(p, 1, "repeat_sdpa")
        assert f"{r[0]:.3f}" == "0.439" and f"{statistics.median(r[6:]):.2f}" == "0.19"
        late = times(p, 1, "kernel")[6:]
        base = times(p, 1, ROWS[1]["fair"]["baseline"])[6:]
        assert sorted(late)[-2] < min(base) < max(late)
    assert "took 0.439 ms, and it settled at 0.19 ms" in doc
    old = json.loads((ROOT / "results/kernel_bench.json").read_text())["rows"][0]
    assert f"first and once, at {old['sdpa_ms']:.3f} ms" in doc
    # an inference, and said to be one: the old file holds no clock
    assert (
        "That fits a baseline timed before the clock had risen, but the old run did not "
        "record its clock."
    ) in doc
    assert "**Why batch 1 moved, as far as the data shows.**" in doc
    old_file = (ROOT / "results/kernel_bench.json").read_text().lower()
    assert "mhz" not in old_file and "clock" not in old_file
    src = (ROOT / "bench/kernel_bench.py").read_text()
    assert src.index("ms_sdpa = time_fn(") < src.index("ms_tri1 = time_fn(")
    g = [ROWS[32]["median_ms"][a][0] for a in ("sdpa_gqa", "sdpa_grouped")]
    assert f"({g[0]:.2f} ms against {g[1]:.2f} at batch 32, first pass)" in text
    for b in (16, 32):
        m = ROWS[b]["median_ms"]
        assert all(x > 2 * y for x, y in zip(m["sdpa_gqa"], m["sdpa_grouped"]))


def test_one_backend_ran_every_sdpa_arm():
    got = {
        b
        for d in RAW.values()
        for c in d["cells"]
        for names in c["backends"].values()
        for b in names
    }
    assert got == {"aten::_scaled_dot_product_efficient_attention"}
    assert (
        "SDPA ran PyTorch's memory-efficient backend in every arm, so sdpa_gqa copied "
        "nothing either."
    ) in outcome()
    assert "`enable_gqa=True`, on a backend that takes the KV heads as stored." in flat(
        "README.md"
    )


def test_one_session_on_one_card_and_how_its_figures_round():
    setup = json.loads((D / "setup.json").read_text())
    assert {RAW[p]["session"] for p in PASSES} == {setup["session"]}
    # the files record the card's model, not its id; the passes ran one device
    assert {RAW[p]["environment"]["gpu"] for p in PASSES} == {"Tesla T4"}
    row = next(
        x
        for x in (ROOT / "README.md").read_text().splitlines()
        if x.startswith("| Decode-attention kernel, contiguous KV")
    )
    assert "One session on one T4." in row
    # down() and up() above are the rule the figures are checked with
    assert (
        "The kernel's speedups are rounded down at both ends of a range, and "
        "PyTorch's lead is rounded up."
    ) in outcome()
