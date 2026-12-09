"""docs/l4_attn_sweep.md's Result section against the run files in
results/l4_attn_sweep/: every verdict derived from the prediction's
interval, every quoted number recomputed, and the prediction itself
unchanged since it was merged."""

from __future__ import annotations

import json
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "l4_attn_sweep"
DOC = ROOT / "docs" / "l4_attn_sweep.md"
# the merge that froze the prediction (PR 44) and the commit the run measured
FROZEN_AT = "626b3cec3364"
PIN = "5aea51ffba27"
UNIQUE_KV = 726_663_168  # bytes of K and V the batch-32, context-396 cell reads
CELLS = [
    (0, 80, 8),
    (0, 80, 32),
    (0, 396, 8),
    (0, 396, 32),
    (320, 396, 8),
    (320, 396, 32),
]
SERVED_TC = "tc_L32_w4_s1"


def _j(name):
    return json.loads((RUN / name).read_text())


def _result_section():
    text = DOC.read_text()
    assert text.count("\n## Result\n") == 1
    return text.split("\n## Result\n", 1)[1]


def flat() -> str:
    return " ".join(_result_section().split())


def sweep():
    """(shared, ctx, B) -> name with split -> {mean, min, max}"""
    return {
        (r["shared"], r["ctx"], r["B"]): r["ms_per_step"]
        for r in _j("attn_sweep.json")["rows"]
    }


def best(cell, prefix):
    m = sweep()[cell]
    return min((v["mean"], k) for k, v in m.items() if k.startswith(prefix))


def correct():
    return _j("attn_correct.json")


def tc_rows():
    return [r for r in correct()["cases"] if str(r["kernel"]).startswith("tc_")]


def minutes():
    return _j("setup.result.json")["minutes"] + _j("done.result.json")["minutes"]


def measured():
    c = correct()
    big = (0, 396, 32)
    m = sweep()
    return {
        "1": (
            c["all_pass"]
            and all(r["pass"] for r in c["cases"])
            and all(g["pass"] for g in c["graph"])
            and all(
                r["dot_operand_dtypes"] == [["f16", "f16"], ["f16", "f16"]]
                for r in tc_rows()
            )
            and max(r["max_abs_vs_torch_ref"] for r in tc_rows()) < 4e-3
        ),
        "2": (m[big]["fused_s1"]["mean"], m[big]["fused_gqa_s1"]["mean"]),
        "3": (best(big, "ph_")[0], m[big]["fused_s1"]["mean"] - best(big, "ph_")[0]),
        "4": (best(big, "tc_")[0], best(big, "ph_")[0] - best(big, "tc_")[0]),
        "5a": best((0, 396, 8), "tc_")[0],
        "5b": int(best((0, 396, 8), "tc_")[1].rsplit("_s", 1)[1]),
        "6": best((0, 80, 32), "tc_")[0],
        "7": 1 - best((320, 396, 32), "tc_")[0] / best(big, "tc_")[0],
        "8": minutes(),
    }


def expected_verdicts():
    x = measured()
    within = lambda v, lo, hi: lo <= v <= hi  # noqa: E731
    v = {
        "1": x["1"],
        "2": within(x["2"][0], 7.35, 8.99)
        and within(x["2"][1], 32.115 * 0.9, 32.115 * 1.1),
        "3": within(x["3"][0], 4.5, 6.5) and x["3"][1] >= 1.5,
        "4": within(x["4"][0], 2.5, 5.0) and x["4"][1] >= 1.0,
        "5a": within(x["5a"], 0.6, 1.6),
        "5b": x["5b"] in (2, 4),
        "6": within(x["6"], 0.6, 1.8),
        "7": within(x["7"], 0.15, 0.65),
        "8a": x["8"] <= 40,
        # "about 15 minutes" had no interval; within a fifth of it counts
        "8b": within(x["8"], 12, 18),
    }
    return {k: "hit" if ok else "miss" for k, ok in v.items()}


def score_rows():
    body = _result_section().split("<!-- l4-attn-sweep-score:start -->")[1]
    body = body.split("<!-- l4-attn-sweep-score:end -->")[0]
    out = {}
    for r in body.strip().splitlines()[2:]:
        cols = [c.strip() for c in r.strip("|").split("|")]
        out[cols[0]] = cols
    return out


def test_every_part_ran_on_the_pinned_commit():
    setup = _j("setup.result.json")
    assert setup["sha"].startswith(PIN) and setup["dirty"] == ""
    assert _j("done.result.json")["rc"] == {"attn_correct": 0, "attn_sweep": 0}
    env = _j("attn_sweep.json")["env"]
    assert (
        env["gpu"] == "NVIDIA L4"
        and PIN.startswith(env["git"])
        and not env["git_dirty"]
    )
    assert correct()["env"]["gpu"] == "NVIDIA L4"


def test_verdicts_follow_from_the_data():
    rows = score_rows()
    want = expected_verdicts()
    assert set(rows) == set(want)
    assert {k: r[3] for k, r in rows.items()} == want
    misses = sum(v == "miss" for v in want.values())
    assert f"{['No', 'One', 'Two', 'Three'][misses]} of ten missed." in flat()


def test_measured_column_quotes_the_data():
    x, rows = measured(), score_rows()
    c = correct()
    tc_err = max(r["max_abs_vs_torch_ref"] for r in tc_rows())
    assert f"{len(c['cases'])} of {len(c['cases'])} rows" in rows["1"][2]
    assert f"{len(c['graph'])} of {len(c['graph'])} graph checks" in rows["1"][2]
    assert f"{tc_err:.5f}".rstrip("0") in rows["1"][2]
    assert rows["2"][2] == f"{x['2'][0]:.3f} and {x['2'][1]:.3f} ms"
    b = best((0, 396, 32), "ph_")[1]
    assert (
        f"{x['3'][0]:.3f} ms (`{b.rsplit('_s', 1)[0]}`, split {b.rsplit('_s', 1)[1]})"
        in rows["3"][2]
    )
    assert f"{x['3'][1]:.3f} under" in rows["3"][2]
    b = best((0, 396, 32), "tc_")[1]
    assert (
        f"{x['4'][0]:.3f} ms (`{b.rsplit('_s', 1)[0]}`, split {b.rsplit('_s', 1)[1]})"
        in rows["4"][2]
    )
    assert f"{x['4'][1]:.3f} under" in rows["4"][2]
    assert rows["5a"][2] == f"{x['5a']:.3f} ms"
    assert rows["5b"][2] == f"split {x['5b']}"
    assert rows["6"][2] == f"{x['6']:.3f} ms"
    assert rows["7"][2] == f"{100 * x['7']:.1f}%"
    assert rows["8a"][2] == rows["8b"][2] == f"{x['8']:.1f} minutes"


def test_the_time_table_quotes_the_sweep():
    sec = _result_section()
    names = {
        (0, 80, 8): "batch 8, context 80",
        (0, 80, 32): "batch 32, context 80",
        (0, 396, 8): "batch 8, context 396",
        (0, 396, 32): "batch 32, context 396",
        (320, 396, 8): "batch 8, context 396, 320 shared",
        (320, 396, 32): "batch 32, context 396, 320 shared",
    }
    m = sweep()
    for cell in CELLS:
        row = (
            f"| {names[cell]} | {m[cell]['fused_s1']['mean']:.3f} | "
            f"{best(cell, 'ph_')[0]:.3f} | {m[cell][SERVED_TC]['mean']:.3f} |"
        )
        assert row in sec, row


def test_the_ranges_behind_the_comparisons_do_not_overlap():
    for cell, m in sweep().items():
        served, ph, tc = m["fused_s1"], m[best(cell, "ph_")[1]], m[SERVED_TC]
        assert ph["max"] < served["min"], cell
        assert tc["max"] < ph["min"], cell
        for k in ("ph_L64_w4_s1", "ph_L128_w4_s1"):
            assert m[k]["max"] < served["min"], (cell, k)


def test_the_served_choice_meets_the_decision_rule():
    m = sweep()
    assert all(r["pass"] for r in correct()["cases"] if r["kernel"] == SERVED_TC[:-3])
    assert m[(0, 396, 32)][SERVED_TC]["mean"] < 4.5
    ratios = [m[c][SERVED_TC]["mean"] / m[c]["fused_s1"]["mean"] for c in CELLS]
    assert all(m[c][SERVED_TC]["max"] < m[c]["fused_s1"]["min"] for c in CELLS)
    assert f"takes {max(ratios):.3f} of the served kernel's time or less" in flat()
    # the fastest single configuration at batch 32, context 396
    assert best((0, 396, 32), "tc_")[1] == SERVED_TC


def test_the_prose_quotes_the_run():
    f, m = flat(), sweep()
    big = m[(0, 396, 32)]
    for ms, name in (
        (big[SERVED_TC]["mean"], "tc"),
        (big["fused_s1"]["mean"], "served"),
    ):
        gbs = UNIQUE_KV / ms / 1e6
        assert f"{gbs:.0f} GB/s" in f, name
    assert f"{UNIQUE_KV / 1e6:.0f} MB of unique KV" in f
    b8 = m[(0, 396, 8)]
    assert (
        f"{b8['tc_L32_w4_s1']['mean']:.3f} ms at split 1 against "
        f"{b8['tc_L32_w4_s2']['mean']:.3f} at split 2" in f
    )
    ph = [r for r in correct()["cases"] if str(r["kernel"]).startswith("ph_")]
    served = [r for r in correct()["cases"] if r["kernel"] == "per_head"]
    n_ph = sum(r["out_bitexact_vs_unfused"] for r in ph)
    n_sv = sum(r["out_bitexact_vs_unfused"] for r in served)
    assert (
        f"{n_ph} of the {len(ph)} per-head rows are, against {n_sv} of {len(served)}"
        in f
    )
    tc_err = max(r["max_abs_vs_torch_ref"] for r in tc_rows())
    assert (
        f"largest error against the fp32 torch reference here was {tc_err:.5f}".rstrip(
            "0"
        )
        in f
    )
    sh8 = m[(320, 396, 8)]
    b = best((320, 396, 8), "tc_")
    assert f"({b[0]:.3f} ms) is `{b[1].rsplit('_s', 1)[0]}`" in f
    assert f"takes {sh8[SERVED_TC]['mean']:.3f} there" in f
    s, c = _j("setup.result.json"), _j("attn_correct.result.json")
    sw = _j("attn_sweep.result.json")
    assert (
        f"Setup took {s['minutes']:.1f} minutes and the two parts {sw['minutes']:.1f}"
        in f
    )
    assert (
        f"(`attn_correct` {c['minutes']:.1f}, `attn_sweep` {sw['minutes'] - c['minutes']:.1f})"
        in f
    )


def test_the_run_commit_and_the_vllm_figures_are_quoted_from_their_sources():
    f = flat()
    assert f"commit `{_j('setup.result.json')['sha'][:12]}`" in f
    # vLLM's decode kernel, from the 7B profile's cache-off step profile
    gap = ROOT / "results" / "l4_7b_gap" / "stepprof_vllm_cache_off.json"
    off = {(r["B"], r["ctx_tokens"]): r for r in json.loads(gap.read_text())["results"]}
    flash80 = sum(
        k["gpu_ms_per_step"]
        for k in off[(32, 80)]["top_kernels"]
        if "flash_fwd" in k["kernel"]
    )
    (dec,) = [
        k for k in off[(32, 396)]["top_kernels"]
        if "flash_fwd_splitkv_kernel" in k["kernel"] and k["calls_per_step"] > 1
    ]  # fmt: skip
    est = dec["gpu_ms_per_step"] * 28 / dec["calls_per_step"]
    assert (
        f"took {flash80:.2f} ms a step at batch 32, context 80, "
        f"and about {round(est, 1)} at 396 (an estimate)" in f
    )


def test_the_pick_among_qualifiers_is_the_fastest_at_the_headline_cell():
    m, f = sweep(), flat()
    q = [
        k for k in m[(0, 396, 32)]
        if k.startswith("tc_") and k.endswith("_s1")
        and m[(0, 396, 32)][k]["mean"] < 4.5
        and all(m[c][k]["max"] < m[c]["fused_s1"]["min"] for c in CELLS)
    ]  # fmt: skip
    t = sorted(m[(0, 396, 32)][k]["mean"] for k in q)
    assert (
        f"All {['no', 'one', 'two', 'three', 'four', 'five'][len(q)]} tensor-core candidates qualify"
        in f
    )
    assert f"takes {t[0]:.3f} to {t[-1]:.3f} ms at batch 32, context 396" in f
    assert "made after the run" in f
    # the trade named in Limits: L32 at batch 32, L128 at batch 8 but unshared 396
    for c in CELLS:
        a, b = m[c]["tc_L32_w4_s1"], m[c]["tc_L128_w4_s1"]
        if c[2] == 32 or c == (0, 396, 8):
            assert a["max"] < b["min"], c
        else:
            assert b["max"] < a["min"], c

    # and the prose states those winners: the batch-32 winner, the batch-8
    # winner and the batch-8 cell it does not win
    def winner(c):
        a, b = m[c]["tc_L32_w4_s1"], m[c]["tc_L128_w4_s1"]
        return "tc_L32_w4" if a["mean"] < b["mean"] else "tc_L128_w4"

    (w32,) = {winner(c) for c in CELLS if c[2] == 32}
    w8 = {c: winner(c) for c in CELLS if c[2] == 8}
    (main8,) = {w for w in w8.values() if list(w8.values()).count(w) > 1}
    (odd,) = [c for c, w in w8.items() if w != main8]
    where = f"{'shared' if odd[0] else 'unshared'} context {odd[1]}"
    assert f"`{w32}` wins at batch 32, `{main8}` at batch 8 except {where}" in f
    a, b = m[(0, 80, 8)]["tc_L32_w4_s1"], m[(0, 80, 8)]["tc_L128_w4_s1"]
    assert f"{a['mean']:.3f} against {b['mean']:.3f} at batch 8, context 80" in f


def test_the_prediction_is_unchanged_since_it_was_merged():
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)

    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")
    frozen = git("show", f"{FROZEN_AT}:docs/l4_attn_sweep.md")
    assert frozen.returncode == 0, frozen.stderr
    assert DOC.read_text().startswith(frozen.stdout)
    assert "## Result" not in frozen.stdout
