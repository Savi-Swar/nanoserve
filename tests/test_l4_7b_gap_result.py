"""docs/l4_7b_gap.md's Result section against the run files in
results/l4_7b_gap/: every quoted number recomputed, every verdict derived
from the prediction's interval, and the prediction itself unchanged since
it was merged."""

from __future__ import annotations

import json
import pathlib
import re
import statistics
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "l4_7b_gap"
DOC = ROOT / "docs" / "l4_7b_gap.md"
# the merge that froze the prediction (PR 42)
FROZEN_AT = "9f17538acb49"
PER_TOK = 28 * 2 * 4 * 128 * 2  # the 7B's K and V bytes per token, fp16


def _j(name):
    return json.loads((RUN / name).read_text())


def _result_section():
    text = DOC.read_text()
    assert text.count("\n## Result\n") == 1
    return text.split("\n## Result\n", 1)[1]


def micro():
    """(shared, ctx, B) -> variant -> {mean, min, max} at split 1."""
    return {
        (r["shared"], r["ctx"], r["B"]): {
            k[: -len("_s1")]: v
            for k, v in r["ms_per_step"].items()
            if k.endswith("_s1")
        }
        for r in _j("attn_micro.json")["rows"]
    }


def nano(flag):
    return {
        (r["B"], r["ctx_tokens"]): r for r in _j(f"stepprof_f{flag}.json")["results"]
    }


def vllm(cache):
    rs = _j(f"stepprof_vllm_cache_{cache}.json")["results"]
    return {(r["B"], r["ctx_tokens"]): r for r in rs}


def kernel_ms(row, part):
    return sum(t["gpu_ms_per_step"] for t in row["top_kernels"] if part in t["kernel"])


def screen():
    cells = _j("headline_gqa_vllm_first.json")["cells"]
    tps = {
        (c["server"].split("/")[0], c["concurrency"]): statistics.mean(
            r["tokens_per_s"] for r in c["runs"]
        )
        for c in cells
    }
    return {C: tps[("nanoserve", C)] / tps[("vllm", C)] for C in (8, 32)}


def self_stable(server, C):
    for c in _j("headline_gqa_vllm_first.json")["cells"]:
        if c["server"].startswith(server) and c["concurrency"] == C:
            texts = {}
            for r in c["runs"]:
                for s in r["samples"]:
                    texts.setdefault(s["prompt_id"], set()).add(s["text_sha"])
            return sum(len(v) == 1 for v in texts.values())
    raise KeyError(server)


def measured():
    m, f1, f2 = micro(), nano(1), nano(2)
    on, off = vllm("on"), vllm("off")
    w8 = [m[c]["fused_w8"]["mean"] / m[c]["fused"]["mean"] for c in m]
    gemm = [f2[k]["gemm_ms_per_step"] / f1[k]["gemm_ms_per_step"] - 1 for k in f1]
    attn396 = kernel_ms(f1[(32, 396)], "_fused_rope_kv_attn_kernel")
    sc = screen()
    return {
        "1a": m[(0, 396, 32)]["fused"]["mean"] - m[(0, 80, 32)]["fused"]["mean"],
        "1b": 1 - m[(320, 396, 32)]["fused"]["mean"] / m[(0, 396, 32)]["fused"]["mean"],
        "2a": m[(0, 396, 32)]["fused_gqa"]["mean"] - m[(0, 396, 32)]["fused"]["mean"],
        "2b": m[(0, 396, 8)]["fused_gqa"]["mean"] - m[(0, 396, 8)]["fused"]["mean"],
        "3": w8,
        "4a": f1[(32, 396)]["step_ms_mean"] - f1[(32, 80)]["step_ms_mean"],
        "4b": [
            f1[(B, 396)]["gpu_busy_ms_per_step"] / f1[(B, 396)]["step_ms_mean"]
            for B in (8, 32)
        ],
        "4c": max(abs(g) for g in gemm),
        "4d": f2[(32, 396)]["step_ms_mean"] - f1[(32, 396)]["step_ms_mean"],
        "5a": off[(32, 396)]["step_ms"] - off[(32, 80)]["step_ms"],
        "5b": on[(32, 396)]["step_ms"] - on[(32, 80)]["step_ms"],
        "5c": [kernel_ms(v[(32, 396)], "flash_fwd") / attn396 for v in (on, off)],
        "6a": sc[32],
        "6b": sc[8],
        "6c": (25, min(self_stable("vllm", C) for C in (8, 32))),
        "7": _j("done.result.json")["minutes"] + _j("setup.result.json")["minutes"],
    }


# the prediction's intervals; a verdict is "hit" when the measured value
# falls inside (2a, 2b, 4d: positive = the grouped kernel took longer)
INTERVALS = {
    "1a": (3.0, 6.0),
    "1b": (0.0, 0.25),
    "2a": (-3.0, 0.5),
    "2b": (0.0, 1.5),
    "4a": (3.5, 6.5),
    "4d": (-3.0, 0.5),
    "5a": (1.5, 3.0),
    "5b": (0.8, 2.0),
    "6a": (0.91, 0.97),
    "6b": (0.93, 0.98),
    "7": (0.0, 75.0),
}


def expected_verdicts():
    x = measured()
    v = {k: lo <= x[k] <= hi for k, (lo, hi) in INTERVALS.items()}
    v["3"] = all(0.85 <= r <= 1.15 for r in x["3"])
    v["4b"] = all(b >= 0.95 for b in x["4b"])
    v["4c"] = x["4c"] < 0.02
    v["5c"] = all(r <= 0.5 for r in x["5c"])
    shared, self_min = x["6c"]
    v["6c"] = shared <= self_min
    return {k: "hit" if ok else "miss" for k, ok in v.items()}


def score_rows():
    sec = _result_section()
    body = sec.split("<!-- l4-7b-gap-score:start -->")[1].split(
        "<!-- l4-7b-gap-score:end -->"
    )[0]
    rows = [r for r in body.strip().splitlines()[2:]]
    out = {}
    for r in rows:
        cols = [c.strip() for c in r.strip("|").split("|")]
        out[cols[0]] = cols
    return out


def test_every_part_ran_on_the_pinned_commit():
    done = _j("done.result.json")
    assert set(done["rc"].values()) == {0} and len(done["rc"]) == 6
    setup = _j("setup.result.json")
    assert setup["sha"].startswith("ba5dee3c8fda") and setup["dirty"] == ""
    assert _j("attn_micro.json")["env"]["gpu"] == "NVIDIA L4"
    for f in (1, 2):
        env = _j(f"stepprof_f{f}.json")["environment"]
        assert env["fused_attn"] == str(f) and env["git_dirty"] is False
    assert _j("stepprof_vllm_cache_on.json")["environment"]["prefix_caching"] is True
    assert _j("stepprof_vllm_cache_off.json")["environment"]["prefix_caching"] is False


def test_verdicts_follow_from_the_data():
    rows = score_rows()
    want = expected_verdicts()
    assert set(rows) == set(want)
    assert {k: r[3] for k, r in rows.items()} == want
    n_miss = sum(v == "miss" for v in want.values())
    assert (
        f"{['Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight'][n_miss]} of sixteen missed"
        in _result_section()
    )
    assert len(want) == 16


def test_measured_column_quotes_the_data():
    x, rows = measured(), score_rows()
    got = {k: r[2] for k, r in rows.items()}
    assert got["1a"] == f"{x['1a']:.2f} ms"
    assert got["1b"] == f"{100 * x['1b']:.1f}%"
    assert got["2a"] == f"{x['2a']:.2f} ms more"
    assert got["2b"] == f"{x['2b']:.2f} ms more"
    within = sum(0.85 <= r <= 1.15 for r in x["3"])
    assert got["3"] == (
        f"{within} of {len(x['3'])} cells; 8 warps took "
        f"{min(x['3']):.3f} to {max(x['3']):.3f} of the time"
    )
    assert got["4a"] == f"{x['4a']:.2f} ms"
    assert got["4b"] == " and ".join(f"{100 * b:.1f}%" for b in sorted(x["4b"]))
    assert got["4c"] == f"up to {100 * x['4c']:.1f}% apart"
    assert got["4d"] == f"{x['4d']:.2f} ms more"
    assert got["5a"] == f"{x['5a']:.2f} ms" and got["5b"] == f"{x['5b']:.2f} ms"
    on, off = x["5c"]
    assert got["5c"] == f"{on:.2f} (cache on), {off:.2f} (off)"
    assert got["6a"] == f"{x['6a']:.3f}" and got["6b"] == f"{x['6b']:.3f}"
    assert round(x["7"]) == 31 and got["7"] == "31 minutes"


def test_the_time_table_quotes_the_profiles():
    f1, on, off = nano(1), vllm("on"), vllm("off")
    sec = _result_section()

    def gemm(r):
        return kernel_ms(r, "gemm")

    step = [f1[(32, 80)]["step_ms_mean"], f1[(32, 396)]["step_ms_mean"]]
    step += [
        off[(32, 80)]["step_ms"],
        off[(32, 396)]["step_ms"],
        on[(32, 396)]["step_ms"],
    ]
    gem = [f1[(32, 80)]["gemm_ms_per_step"], f1[(32, 396)]["gemm_ms_per_step"]]
    gem += [gemm(off[(32, 80)]), gemm(off[(32, 396)]), gemm(on[(32, 396)])]
    at = [kernel_ms(f1[(32, c)], "_fused_rope_kv_attn_kernel") for c in (80, 396)]
    at += [kernel_ms(off[(32, c)], "flash_fwd") for c in (80, 396)]
    at += [kernel_ms(on[(32, 396)], "flash_fwd")]
    for label, vals in (
        ("step wall, ms", step),
        ("GEMMs, ms", gem),
        ("attention kernel, ms", at),
    ):
        assert f"| {label} | " + " | ".join(f"{v:.2f}" for v in vals) + " |" in sec
    # the gap is the kernel: per-head minus flash against the step gap
    for c, kgap, sgap in ((80, "2.85", "2.78"), (396, "5.80", "5.50")):
        k = kernel_ms(f1[(32, c)], "_fused_rope_kv_attn_kernel") - kernel_ms(
            off[(32, c)], "flash_fwd"
        )
        s = f1[(32, c)]["step_ms_mean"] - off[(32, c)]["step_ms"]
        assert (f"{k:.2f}", f"{s:.2f}") == (kgap, sgap)
    # the step walls are apart within their runs
    for c in (80, 396):
        assert f1[(32, c)]["step_ms_min"] > off[(32, c)]["step_ms_max"]
    unique = 32 * 396 * PER_TOK
    assert f"{unique / 1e6:.0f} MB" == "727 MB"
    assert round(unique / at[1] / 1e6) == 76 and round(unique / at[3] / 1e6) == 191
    assert "at 76 GB/s, vLLM's at 191 GB/s" in sec


def test_the_ranges_behind_the_comparisons_do_not_overlap():
    m = micro()
    for cell, v in m.items():
        assert v["fused_w8"]["max"] < v["fused"]["min"], cell  # 8 warps faster
        assert v["fused_gqa"]["min"] > v["fused"]["max"], cell  # grouped slower
    sec = _result_section()
    assert f"{m[(0, 396, 32)]['fused_gqa']['mean']:.3f} ms" in sec
    assert f"per-head kernel's {m[(0, 396, 32)]['fused']['mean']:.3f}" in sec
    d = m[(0, 396, 32)]["fused"]["mean"] - m[(0, 396, 32)]["fused_w8"]["mean"]
    assert f"{d:.3f} ms less at batch 32" in sec


def test_the_prediction_is_unchanged_since_it_was_merged():
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)

    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")
    frozen = git("show", f"{FROZEN_AT}:docs/l4_7b_gap.md")
    assert frozen.returncode == 0, frozen.stderr
    assert DOC.read_text().startswith(frozen.stdout)
    assert "## Result" not in frozen.stdout


def test_the_screen_line_matches_its_report():
    md = (RUN / "headline_gqa_vllm_first.md").read_text()
    sc = screen()
    for C in (8, 32):
        pct = re.search(rf"concurrency {C}: nanoserve\S* / vllm/cuda = (\d+)%", md)
        assert pct and int(pct.group(1)) == round(100 * sc[C])
