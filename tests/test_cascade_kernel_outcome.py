"""The T4 cascade-kernel session's outcome (docs/cascade_kernel_t4.md,
"Outcome (2026-12-25)"): the pushed prediction is a byte prefix of the doc,
the committed summary is the pinned scorer's verdict on the committed
session files, and every figure in the outcome and the README paragraph is
read from them."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from bench import cascade_kernel_summary as s
from tests.test_readme_numbers import directed

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "cascade_kernel_t4.md"
RES = ROOT / "results" / "cascade_kernel_t4"
SESSION = RES / "session"
PIN = "2730ee93a22c27700426187d98f0bb71490a7aa3"
# the prediction as pushed in PR 129, before the run
PUSHED_BYTES = 7559
PUSHED_SHA256 = "7d7e02cf72d1ba5e94fa250ec815b3ba4311bef2e9acadb4874f1291184e63ea"


def _j(path: Path):
    return json.loads(path.read_text())


def _summary() -> dict:
    return _j(RES / "summary.json")


def _flat(text: str) -> str:
    return " ".join(text.split())


def _outcome() -> str:
    return _flat(DOC.read_text().split("## Outcome (2026-12-25)", 1)[1])


def _ms(t: dict) -> tuple[float, float, float]:
    return t["mean"], t["min"], t["max"]


def _confirm_row(shared: int, ctx: int) -> dict:
    return s.cell(_j(SESSION / "cascade_confirm.json"), shared, ctx)


def test_the_pushed_prediction_is_a_byte_prefix():
    raw = DOC.read_bytes()
    assert hashlib.sha256(raw[:PUSHED_BYTES]).hexdigest() == PUSHED_SHA256
    assert raw[:PUSHED_BYTES].endswith(b"\n")
    assert raw.decode().count("## Outcome (2026-12-25)") == 1
    assert raw[PUSHED_BYTES:].decode().startswith("\n## Outcome (2026-12-25)\n")


def test_the_pin_is_the_merge_of_the_prediction():
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)

    shown = git("show", f"{PIN}:docs/cascade_kernel_t4.md")
    if shown.returncode != 0:  # a shallow clone without the pin
        return
    assert hashlib.sha256(shown.stdout.encode()).hexdigest() == PUSHED_SHA256
    for path in (
        "bench/cascade_kernel_summary.py",
        "scripts/kaggle_cascade_kernel_t4.py",
    ):
        pinned = git("show", f"{PIN}:{path}").stdout
        assert pinned == (ROOT / path).read_text(), path


def test_the_session_ran_at_the_pin_on_a_t4():
    setup = _j(SESSION / "setup.result.json")
    assert setup["sha"] == PIN and setup["dirty"] == ""
    assert setup["nvidia_smi"].startswith("Tesla T4")
    done = _j(SESSION / "done.result.json")
    assert done["parts"] == ["setup", "cuda", "cascade_sweep", "cascade_confirm"]
    assert set(done["rc"].values()) == {0}
    cuda = _j(SESSION / "cuda.result.json")
    assert (cuda["tests"], cuda["failures"], cuda["errors"], cuda["skipped"]) == (
        4,
        0,
        0,
        0,
    )
    assert "pick: cs_M16_L64_p5_w4" in (SESSION / "cascade_confirm.log").read_text()


def test_the_summary_is_the_pinned_scorers_verdict_on_the_committed_files():
    got = s.score(s.load_dir(str(SESSION)), PIN)
    assert json.dumps(got, indent=1) + "\n" == (RES / "summary.json").read_text()
    assert got["verdict"] == "no_go" and got["narrow"] is False
    assert got["items_held"] == 5 and all(got["items"].values())
    assert got["pick"] == "cs_M16_L64_p5_w4" and got["sha"] == PIN


def test_the_outcome_table_is_the_summarys():
    text, sm = _outcome(), _summary()
    assert text.startswith("**No-go.** The session is valid and all five items held")
    saving = sm["saving"]
    assert saving["apart"] and sm["cost_unshared_ctx80"]["apart"]
    assert (
        f"| 3. The saving | 0.4 to 2.0 ms | {saving['saves_ms']:.2f} ms, ranges apart | yes |"
        in text
    )
    cost = -sm["cost_unshared_ctx80"]["saves_ms"]
    assert (
        f"| 5. Cost with nothing shared | 0.05 to 0.9 ms | {cost:.2f} ms, ranges apart | yes |"
        in text
    )
    assert f"| 4. Which kind | a cascade pair | {sm['pick']}, with dots | yes |" in text
    assert f"all {len(sm['candidates'])} candidates compiled" in text
    assert f"under the {sm['needed_ms']:.2f} ms line" in text
    # every candidate was timed and checked in every sweep cell; none refused
    sweep = _j(SESSION / "cascade_sweep.json")
    for row in sweep["rows"]:
        assert row["candidate_errors"] == {}
        assert len(row["candidate_check"]) == len(s.CANDIDATES)


def test_correctness_figure_is_the_confirm_parts_largest_difference():
    worst = 0.0
    for shared, ctx in s.CELLS:
        c = _confirm_row(shared, ctx)["candidate_check"]["cs_M16_L64_p5_w4_s1"]
        assert c["pools_bitexact"] is True
        worst = max(worst, c["max_abs_vs_per_head"], c["max_abs_vs_torch_ref"])
    assert worst <= s.TOL
    assert f"at most {worst:.5f} from the per-head kernel" in _outcome()


def test_the_timing_figures_are_the_confirm_parts():
    text = _outcome()
    k = "cs_M16_L64_p5_w4_s1"
    sh = _confirm_row(320, 396)["ms_per_step"]
    m, lo, hi = _ms(sh["fused_s1"])
    assert f"served kernel took {m:.2f} ms a step ({lo:.2f} to {hi:.2f})" in text
    m, lo, hi = _ms(sh[k])
    assert f"the pick {m:.2f} ({lo:.2f} to {hi:.2f})" in text
    u80 = _confirm_row(0, 80)["ms_per_step"]
    m, lo, hi = _ms(u80["fused_s1"])
    pm, plo, phi = _ms(u80[k])
    assert (
        f"At 80 tokens {m:.2f} ms ({lo:.2f} to {hi:.2f}) against the pick's "
        f"{pm:.2f} ({plo:.2f} to {phi:.2f})" in text
    )
    u396 = _confirm_row(0, 396)["ms_per_step"]
    assert (
        f"at 396 tokens {u396['fused_s1']['mean']:.2f} against {u396[k]['mean']:.2f}"
        in text
    )
    assert "(15 repeats)" in text and s.CONFIRM_REPEATS == 15
    sm = _summary()
    assert f"the same pick saved {sm['pick_in_sweep']['saves_ms']:.2f} ms" in text
    share = 100 * sm["saving"]["saves_ms"] / sm["needed_ms"]
    assert (
        f"{sm['saving']['saves_ms']:.2f} ms is {share:.0f}% of the 0.94 needed" in text
    )


def test_the_inferred_split_is_the_sum_and_difference_stated():
    sm, text = _summary(), _outcome()
    prefix = sm["saving"]["saves_ms"] - sm["cost_unshared_ctx80"]["saves_ms"]
    assert f"the prefix pass saves about {prefix:.2f} ms" in text
    assert f"under about {prefix - sm['needed_ms']:.2f} ms a step" in text
    assert "That split is inferred" in text
    # the estimate the prediction gave, as pushed
    pushed = _flat(DOC.read_text()[:PUSHED_BYTES])
    assert "a saving near 1.26 ms before the second launch" in pushed
    assert "My estimate after them is 1.0 ms." in pushed
    assert "saving near 1.26 ms" in text and "at about 0.26 ms" in text


def test_the_broadcast_figures_are_the_sweeps():
    sm, text = _summary(), _outcome()
    rows = {c["kind"]: c for c in sm["candidates"]}
    cb = [c for k, c in rows.items() if k.startswith("cb_")]
    gb = [c for k, c in rows.items() if k.startswith("gb_")]
    assert len(cb) == 7 and len(gb) == 4
    slower = [
        -c[cell]["saves_ms"] for c in cb for cell in ("shared0_ctx80", "shared0_ctx396")
    ]
    assert f"cb_ pairs were {min(slower):.1f} to {max(slower):.1f} ms slower" in text
    shared = [c["shared320_ctx396"]["ms"] for c in cb]
    assert f"took {min(shared):.1f} to {max(shared):.1f} ms in the shared cell" in text
    every = [c[cell]["ms"] for c in gb for cell in c if cell != "kind"]
    assert len(every) == 12
    assert (
        f"gb_ kernels took {min(every):.1f} to {max(every):.1f} ms in every cell"
        in text
    )


def test_the_hours_are_the_kernel_logs_and_the_parts():
    log = json.loads((SESSION / "kernel.log").read_text())
    hours = log[-1]["time"] / 3600
    text = _outcome()
    assert f"the kernel {hours:.2f} h by its log" in text
    assert f"the session ran {hours:.2f} h" in text
    minutes = _j(SESSION / "done.result.json")["minutes"]
    assert f"The parts took {minutes:.1f} minutes" in text
    assert "Predicted about 0.35 h" in text
    assert "About 0.35 h of one T4" in _flat(DOC.read_text()[:PUSHED_BYTES])


def test_the_readme_dates_the_attempt_beside_the_old_miss():
    readme = _flat((ROOT / "README.md").read_text())
    sm = _summary()
    assert (
        "**Reattempted on 2026-12-25 with a cascade attention kernel, and missed again.**"
        in readme
    )
    cascades = [c["kind"] for c in sm["candidates"] if c["kind"][:2] in ("cs", "cb")]
    assert (
        f"timed {len(sm['candidates'])} attention kernels alone, {len(cascades)} of "
        "them sharing one read of the common prompt across the batch's rows" in readme
    )
    # the other four are the grouped kernel, one launch and no cascade
    assert len(sm["candidates"]) - len(cascades) == 4
    assert all(
        c["kind"].startswith("gb_")
        for c in sm["candidates"]
        if c["kind"] not in cascades
    )
    # the kernel's saving rounds down in README.md; the needed figure is exact
    assert (
        f"saves {directed(sm['saving']['saves_ms'], '{:.2f}', 'down')} ms a decode "
        "step on shared-prefix "
        f"serving, under the {sm['needed_ms']:.2f} ms the target needs" in readme
    )
    assert "(docs/cascade_kernel_t4.md#outcome-2026-12-25)" in readme
    assert "the 1.10x above stays the best served result" in readme
    # the old miss stays
    assert "at 1.10 times with the fused attention launch on" in readme
    assert (
        "The 1.15x target against vLLM was reattempted on 2026-12-25 behind a "
        "prediction pushed before its run, and missed again (its row above)." in readme
    )
    assert "The 1.15x target against vLLM is being reattempted" not in readme
