"""docs/l4_tc_serve.md's Result section against the run files in
results/l4_tc_serve/: every verdict derived from the prediction's
interval, every quoted number recomputed, and the prediction itself
unchanged since it was merged."""

from __future__ import annotations

import json
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "l4_tc_serve"
DOC = ROOT / "docs" / "l4_tc_serve.md"
# the merge that froze the prediction (PR 46) and the commit the run measured
FROZEN_AT = "75f85e533252"
PIN = "da600813558c"
ORDERS = ("vllm_first", "nanoserve_first")
WORK = {"headline_tc": "shared prefix", "short_tc": "short prompts"}
OLD = {"headline_tc": "headline_fused", "short_tc": "short_fused"}


def _j(name):
    return json.loads((RUN / name).read_text())


def _result_section():
    text = DOC.read_text()
    assert text.count("\n## Result\n") == 1
    return text.split("\n## Result\n", 1)[1]


def flat() -> str:
    return " ".join(_result_section().split())


def summary():
    return _j("summary.json")


def old():
    return json.loads((ROOT / "results" / "one_gpu_7b" / "summary.json").read_text())


def step(flag):
    return {
        (r["B"], r["ctx_tokens"]): r for r in _j(f"stepprof_f{flag}.json")["results"]
    }


def attn(r):
    return sum(
        t["gpu_ms_per_step"]
        for t in r["top_kernels"]
        if "_fused_rope_kv_attn" in t["kernel"]
    )


def ratios(k, c):
    return [summary()[k][c][o]["ratio"] for o in ORDERS]


def minutes():
    return _j("setup.result.json")["minutes"] + _j("done.result.json")["minutes"]


def cuda_counts():
    import xml.etree.ElementTree as ET

    root = ET.parse(RUN / "cuda_tests.xml").getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    return (
        int(suite.get("tests")),
        int(suite.get("skipped")),
        int(suite.get("failures")),
        int(suite.get("errors")),
    )


def expected_verdicts():
    f1, f3 = step(1), step(3)
    tests, skipped, failures, errors = cuda_counts()
    ov = [summary()[k]["32"][o]["same_text"]["overlap"] for k in WORK for o in ORDERS]
    gemm = [abs(f3[k]["gemm_ms_per_step"] / f1[k]["gemm_ms_per_step"] - 1) for k in f1]

    def within(xs, lo, hi):
        return all(lo <= x <= hi for x in xs)

    v = {
        "1": _j("cuda.result.json")["rc"] == 0
        and skipped == 0
        and not failures
        and not errors
        and tests > 0,
        "2": all(
            abs(f1[(32, c)]["step_ms_mean"] / ref - 1) <= 0.03
            for c, ref in ((80, 66.55), (396, 72.01))
        ),
        "3a": 2.5 <= attn(f3[(32, 396)]) <= 5.0,
        "3b": 0.8 <= attn(f3[(32, 80)]) <= 1.8,
        "4": 4 <= f1[(32, 396)]["step_ms_mean"] - f3[(32, 396)]["step_ms_mean"] <= 8
        and max(gemm) < 0.02,
        "5": within(ratios("headline_tc", "32"), 0.96, 1.03),
        "6": within(ratios("short_tc", "32"), 0.98, 1.04),
        "7a": within(ratios("headline_tc", "8"), 0.96, 1.00),
        "7b": within(ratios("short_tc", "8"), 0.97, 1.01),
        "8": min(ov) >= 28,
        "9a": minutes() <= 120,
        "9b": 60 <= minutes() <= 95,
    }
    return {k: "hit" if ok else "miss" for k, ok in v.items()}


def score_rows():
    body = _result_section().split("<!-- l4-tc-serve-score:start -->")[1]
    body = body.split("<!-- l4-tc-serve-score:end -->")[0]
    out = {}
    for r in body.strip().splitlines()[2:]:
        cols = [c.strip() for c in r.strip("|").split("|")]
        out[cols[0]] = cols
    return out


def test_every_part_ran_on_the_pinned_commit():
    s = _j("setup.result.json")
    assert s["sha"].startswith(PIN) and s["dirty"] == ""
    rc = _j("done.result.json")["rc"]
    assert set(rc) == {
        "cuda", "stepprof_f1", "stepprof_f3", "headline_tc_vllm_first",
        "headline_tc_nanoserve_first", "short_tc_vllm_first", "short_tc_nanoserve_first", "summary",
    }  # fmt: skip
    assert all(v == 0 for v in rc.values())
    for flag in ("1", "3"):
        assert _j(f"stepprof_f{flag}.json")["environment"]["fused_attn"] == flag
    for k in WORK:
        for o in ORDERS:
            assert (
                _j(f"{k}_{o}.json")["environment"]["nanoserve_env"][
                    "NANOSERVE_FUSED_ATTN"
                ]
                == "3"
            )
            assert _j(f"{k}_{o}.result.json")["env"]["NANOSERVE_FUSED_ATTN"] == "3"
    f = flat()
    assert f"commit `{s['sha'][:12]}`" in f
    assert (
        f"Setup took {s['minutes']:.1f} minutes and the parts {_j('done.result.json')['minutes']:.1f}"
        in f
    )
    tests, skipped, *_ = cuda_counts()
    assert f"ran {tests} tests with none skipped" in f and skipped == 0


def test_the_served_kernel_is_the_tensor_core_one():
    for (B, ctx), r in step(3).items():
        names = [
            t["kernel"]
            for t in r["top_kernels"]
            if "_fused_rope_kv_attn" in t["kernel"]
        ]
        assert names == ["_fused_rope_kv_attn_gqa_kernel"], (B, ctx)
    for r in step(1).values():
        assert [
            t["kernel"]
            for t in r["top_kernels"]
            if "_fused_rope_kv_attn" in t["kernel"]
        ] == ["_fused_rope_kv_attn_kernel"]
    assert (
        "test_tensor_core_serving_warms_and_compiles_fp16_dots"
        in (RUN / "cuda_tests.xml").read_text()
    )


def test_verdicts_follow_from_the_data():
    rows, want = score_rows(), expected_verdicts()
    assert set(rows) == set(want)
    assert {k: r[3] for k, r in rows.items()} == want
    n = len(want)
    misses = sum(v == "miss" for v in want.values())
    words = ["No", "One", "Two", "Three"]
    assert n == 12 and f"{words[misses]} of twelve missed" in flat()


def test_measured_column_quotes_the_data():
    rows, f1, f3 = score_rows(), step(1), step(3)
    tests, skipped, *_ = cuda_counts()
    assert rows["1"][2] == f"{tests} passed, {skipped} skipped"
    s80, s396 = f1[(32, 80)]["step_ms_mean"], f1[(32, 396)]["step_ms_mean"]
    assert rows["2"][2] == (
        f"{s80:.2f} and {s396:.2f} ms ({100 * (s80 / 66.55 - 1):.1f}% and {100 * (s396 / 72.01 - 1):.1f}%)"
    )
    assert rows["3a"][2] == f"{attn(f3[(32, 396)]):.2f} ms"
    assert rows["3b"][2] == f"{attn(f3[(32, 80)]):.2f} ms"
    drop = f1[(32, 396)]["step_ms_mean"] - f3[(32, 396)]["step_ms_mean"]
    gemm = max(
        abs(f3[k]["gemm_ms_per_step"] / f1[k]["gemm_ms_per_step"] - 1) for k in f1
    )
    assert (
        rows["4"][2]
        == f"{drop:.2f} ms shorter; GEMM within {max(100 * gemm, 0.1):.1f}%"
    )
    assert gemm < 0.001
    for key, (k, c) in {
        "5": ("headline_tc", "32"),
        "6": ("short_tc", "32"),
        "7a": ("headline_tc", "8"),
        "7b": ("short_tc", "8"),
    }.items():
        a, b = ratios(k, c)
        assert rows[key][2] == f"{a:.3f} and {b:.3f}", key
    ov = [summary()[k]["32"][o]["same_text"]["overlap"] for k in WORK for o in ORDERS]
    assert rows["8"][2] == ", ".join(str(x) for x in ov[:-1]) + f" and {ov[-1]}"
    assert rows["9a"][2] == f"{minutes():.1f} timed minutes"
    assert rows["9b"][2] == f"{minutes():.1f}"


def test_the_throughput_table_quotes_the_summary():
    sec, s, o7 = _result_section(), summary(), old()

    def cell(x):
        return f"{x['mean']:.1f} ({x['min']:.1f}-{x['max']:.1f})"

    for k, name in WORK.items():
        for c in ("32", "8"):
            for o in ORDERS:
                x = s[k][c][o]
                order = "vLLM first" if o == "vllm_first" else "nanoserve first"
                row = (
                    f"| {name} | {c} | {order} | {cell(x['nanoserve_prefix'])} | {cell(x['vllm'])} | "
                    f"{x['ratio']:.3f} | {'apart' if x['apart'] else 'overlap'} | {o7[OLD[k]][c][o]['ratio']:.3f} |"
                )
                assert row in sec, row
                # concurrency 32 overlaps everywhere, concurrency 8 is apart everywhere
                assert x["apart"] == (c == "8")
                assert old()[OLD[k]][c][o]["apart"]


def test_the_prose_quotes_the_run():
    f, s, o7 = flat(), summary(), old()
    c32 = [s[k]["32"][o]["ratio"] for k in WORK for o in ORDERS]
    p32 = [o7[OLD[k]]["32"][o]["ratio"] for k in WORK for o in ORDERS]
    assert f"nanoserve served {min(c32):.3f} to {max(c32):.3f} of vLLM's tokens/s" in f
    assert f"the same cells were {min(p32):.3f} to {max(p32):.3f}" in f
    c8 = [s[k]["8"][o]["ratio"] for k in WORK for o in ORDERS]
    assert f"by {100 * (1 - max(c8)):.1f} to {100 * (1 - min(c8)):.1f}%" in f

    def m(k, c, o, side, key):
        return s[k][c][o][side][key]["mean"]

    tp = {
        k: [
            m(k, "32", "vllm_first", side, "tpot_p50_ms")
            for side in ("nanoserve_prefix", "vllm")
        ]
        for k in WORK
    }
    assert (
        f"{tp['headline_tc'][0]:.1f} ms against vLLM's {tp['headline_tc'][1]:.1f} on shared prefix"
        in f
    )
    assert (
        f"{tp['short_tc'][0]:.1f} against {tp['short_tc'][1]:.1f} on short prompts" in f
    )
    for k in WORK:
        for o in ORDERS:
            a, b = (
                s[k]["32"][o]["nanoserve_prefix"]["tpot_p50_ms"],
                s[k]["32"][o]["vllm"]["tpot_p50_ms"],
            )
            assert a["max"] < b["min"], (k, o)
    for k, name in WORK.items():
        n = sorted(m(k, "32", o, "nanoserve_prefix", "ttft_p50_ms") for o in ORDERS)
        v = sorted(m(k, "32", o, "vllm", "ttft_p50_ms") for o in ORDERS)
        assert f"{n[0]:.1f} to {n[1]:.1f}" in f and f"{v[0]:.1f} to {v[1]:.1f}" in f, (
            name
        )
    drops = [
        o7["headline_fused"]["32"][o]["nanoserve_prefix"]["ttft_p50_ms"]["mean"]
        - m("headline_tc", "32", o, "nanoserve_prefix", "ttft_p50_ms")
        for o in ORDERS
    ]
    old_ttft = [
        o7["headline_fused"]["32"][o]["nanoserve_prefix"]["ttft_p50_ms"]["mean"]
        for o in ORDERS
    ]
    assert f"fell by {min(drops):.1f} to {max(drops):.1f} ms" in f
    assert f"(from {old_ttft[0]:.1f} and {old_ttft[1]:.1f})" in f


def test_the_step_table_and_the_kernel_ratios():
    sec, f, f1, f3 = _result_section(), flat(), step(1), step(3)
    for ctx in (80, 396):
        a, b = f1[(32, ctx)], f3[(32, ctx)]
        row = (
            f"| {ctx} | {a['step_ms_mean']:.2f} | {b['step_ms_mean']:.2f} | {attn(a):.2f} | {attn(b):.2f} | "
            f"{a['gemm_ms_per_step']:.2f} / {b['gemm_ms_per_step']:.2f} |"
        )
        assert row in sec, row
    sw = {
        (r["shared"], r["ctx"], r["B"]): r["ms_per_step"]
        for r in json.loads(
            (ROOT / "results" / "l4_attn_sweep" / "attn_sweep.json").read_text()
        )["rows"]
    }

    def sweep(ctx):
        return (
            sw[(0, ctx, 32)]["tc_L32_w4_s1"]["mean"]
            / sw[(0, ctx, 32)]["fused_s1"]["mean"]
        )

    r396, r80 = (
        attn(f3[(32, 396)]) / attn(f1[(32, 396)]),
        attn(f3[(32, 80)]) / attn(f1[(32, 80)]),
    )
    assert (
        f"took {r396:.3f} of the per-head kernel's time at context 396 and {r80:.3f} at context 80, "
        f"against the sweep's {sweep(396):.3f} and {sweep(80):.3f}" in f
    )
    drop = f1[(32, 396)]["step_ms_mean"] - f3[(32, 396)]["step_ms_mean"]
    saved = attn(f1[(32, 396)]) - attn(f3[(32, 396)])
    assert (
        f"shrank by {drop:.2f} ms, {saved - drop:.2f} less than the attention saved"
        in f
    )
    assert f"Attention with flag 1 took {attn(f1[(32, 396)]):.2f} ms here" in f
    assert f"flag 3 came in at {attn(f3[(32, 396)]):.2f} instead of 3.65" in f
    # the whole step was faster this session, not just attention
    last = {
        (r["B"], r["ctx_tokens"]): r
        for r in json.loads(
            (ROOT / "results" / "l4_7b_gap" / "stepprof_f1.json").read_text()
        )["results"]
    }
    a, b = f1[(32, 396)], last[(32, 396)]
    d_step = b["step_ms_mean"] - a["step_ms_mean"]
    d_rest = (b["step_ms_mean"] - attn(b)) - (a["step_ms_mean"] - attn(a))
    assert d_step > 0 and d_rest > 0 and attn(a) < attn(b)
    assert (
        f"was {d_step:.2f} ms shorter than in the profile the model used, {d_rest:.2f} ms of it outside attention"
        in f
    )
    s, o7 = summary(), old()
    fell = sorted(
        o7["headline_fused"]["32"][o]["vllm"]["tpot_p50_ms"]["mean"]
        - s["headline_tc"]["32"][o]["vllm"]["tpot_p50_ms"]["mean"]
        for o in ORDERS
    )
    assert f"also fell, by {fell[0]:.2f} to {fell[1]:.2f} ms" in f
    assert "works the other way, leaving less to save" in f


LINKS = (
    ("nanoserve TTFT, ms", "nanoserve_prefix", "ttft_p50_ms", 1),
    ("nanoserve TPOT, ms", "nanoserve_prefix", "tpot_p50_ms", 2),
    ("vLLM TTFT, ms", "vllm", "ttft_p50_ms", 1),
    ("vLLM TPOT, ms", "vllm", "tpot_p50_ms", 2),
)


def _prediction_model():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "p", ROOT / "tests" / "test_l4_tc_serve.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def links():
    """Each of the model's four inputs moved to its measured value, one at a
    time: (model values, run values, ratio change) per input and order, plus
    the formula's own error against the measured ratio."""
    mod = _prediction_model()
    model, o7, s = mod._model(), old(), summary()
    n_after = (
        mod._j("results/one_gpu_7b/headline_fused_vllm_first.json")["environment"][
            "max_tokens"
        ]
        - 1
    )

    def ratio(nt, nd, vt, vd):
        return (vt + n_after * vd) / (nt + n_after * nd)

    out = {}
    for k, ok in OLD.items():
        saved = model[(ok, "32")]["saved"]
        per = []
        for o in ORDERS:
            a, b = o7[ok]["32"][o], s[k]["32"][o]
            base = [a[side][key]["mean"] for _, side, key, _ in LINKS]
            base[1] -= saved
            run = [b[side][key]["mean"] for _, side, key, _ in LINKS]
            r0 = ratio(*base)
            deltas = []
            for i in range(4):
                x = list(base)
                x[i] = run[i]
                deltas.append(ratio(*x) - r0)
            per.append(
                {
                    "base": base,
                    "run": run,
                    "deltas": deltas,
                    "rest": b["ratio"] - ratio(*run),
                }
            )
        out[k] = per
    return out


def _vals(xs, nd):
    xs = [round(x, nd) for x in xs]
    return f"{xs[0]:.{nd}f}" if xs[0] == xs[1] else f"{xs[0]:.{nd}f}, {xs[1]:.{nd}f}"


def link_rows():
    lk, rows = links(), []
    for i, (name, *_, nd) in enumerate(LINKS):
        cells = []
        for k in WORK:
            per = lk[k]
            cells.append(
                f"{_vals([p['base'][i] for p in per], nd)} → {_vals([p['run'][i] for p in per], nd)}"
            )
            cells.append(" / ".join(f"{p['deltas'][i]:+.4f}" for p in per))
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    rest = " | ".join(
        " | " + " / ".join(f"{p['rest']:+.4f}" for p in lk[k]) for k in WORK
    )
    rows.append(
        f"| formula against the measured ratio |{rest} |".replace("|  |", "| |")
    )
    return rows


def test_the_links_table_moves_each_input_once():
    sec, f, lk = _result_section(), flat(), links()
    for row in link_rows():
        assert row in sec, row
    # the per-link changes and the rest add up to the run's ratio
    s = summary()
    for k in WORK:
        for o, p in zip(ORDERS, lk[k]):
            mod = _prediction_model()
            r0 = next(
                c["model_new"]
                for c in [mod._model()[(OLD[k], "32")]["cells"][ORDERS.index(o)]]
            )
            assert (
                abs(r0 + sum(p["deltas"]) + p["rest"] - s[k]["32"][o]["ratio"]) < 0.002
            )
    # the largest link on shared prefix is nanoserve's time per token
    sh = lk["headline_tc"]
    big = {max(range(4), key=lambda i: abs(p["deltas"][i])) for p in sh}
    assert big == {1}
    gap = [p["base"][1] - p["run"][1] for p in sh]
    assert f"nanoserve's time per token, {min(gap):.1f} ms under the model" in f
    over = [p["run"][1] - p["base"][1] for p in lk["short_tc"]]
    assert f"came in {min(over):.2f} to {max(over):.2f} ms over the model" in f
    assert "likely because" in f and "nothing in the run measures that" in f
    assert "most of why" not in f
    # the word the result avoids: the ranges overlap, so it reports a tie
    assert "The tie at concurrency 32 comes from two opposite gaps" in f
    assert "parity" not in _result_section().lower()


def test_the_readme_row_quotes_this_run():
    s = summary()
    readme = " ".join((ROOT / "README.md").read_text().split())
    (row,) = [
        line
        for line in (ROOT / "README.md").read_text().splitlines()
        if line.startswith("| 7B on one GPU vs vLLM")
    ]
    short, shared = ratios("short_tc", "32"), ratios("headline_tc", "32")
    assert (
        len({f"{x:.2f}" for x in short}) == 1 and len({f"{x:.2f}" for x in shared}) == 1
    )
    assert (
        f"**{short[0]:.2f}x vLLM's tok/s on short prompts, {shared[0]:.2f}x on shared prefix**"
        in row
    )
    c32_apart = {s[k]["32"][o]["apart"] for k in WORK for o in ORDERS}
    c8_apart = {s[k]["8"][o]["apart"] for k in WORK for o in ORDERS}
    assert c32_apart == {False} and "in both orders, ranges overlapping" in row
    c8 = {f"{s[k]['8'][o]['ratio']:.2f}" for k in WORK for o in ORDERS}
    assert len(c8) == 1 and c8_apart == {True}
    assert (
        f"at concurrency 8, {c8.pop()}x on both workloads, vLLM ahead with ranges apart"
        in row
    )
    assert "the whole of the decode step's gap in that kernel" in readme


def test_the_model_against_the_run():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "p", ROOT / "tests" / "test_l4_tc_serve.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model, f = mod._model(), flat()
    new = {"headline_tc": "headline_fused", "short_tc": "short_fused"}
    errs = []
    for k, ok in new.items():
        pred = [c["model_new"] for c in model[(ok, "32")]["cells"]]
        got = ratios(k, "32")
        errs += [abs(a - b) for a, b in zip(pred, got)]
        assert (
            f"{pred[0]:.3f} and {pred[1]:.3f}" in f
            and f"{got[0]:.3f} and {got[1]:.3f}" in f
        )
    assert f"landed within {max(errs):.3f} of the model" in f
    # the starting attention the model used, from the last profile
    assert (
        f"against the {mod._j('results/l4_7b_gap/stepprof_f1.json') and 9.60:.2f} the model started from"
        in f
    )


def test_text_and_gpu_lines():
    f, s = flat(), summary()

    def st(k, o, key, side=None):
        x = s[k]["32"][o]
        return (x[side]["self_text"] if side else x["same_text"])[key]

    ov = {k: [st(k, o, "overlap") for o in ORDERS] for k in WORK}
    same = {k: [st(k, o, "same") for o in ORDERS] for k in WORK}
    assert (
        f"{ov['headline_tc'][0]} and {ov['headline_tc'][1]} of 32 prompts on shared prefix and "
        f"{ov['short_tc'][0]} and {ov['short_tc'][1]} on short prompts" in f
    )
    assert (
        f"same text for {same['headline_tc'][0]} and {same['headline_tc'][1]} (shared) and {same['short_tc'][0]} and {same['short_tc'][1]} (short)"
        in f
    )
    ns = {k: [st(k, o, "same", "nanoserve_prefix") for o in ORDERS] for k in WORK}
    vl = {k: [st(k, o, "same", "vllm") for o in ORDERS] for k in WORK}
    assert (
        f"nanoserve {ns['headline_tc'][0]} and {ns['headline_tc'][1]} (shared), {ns['short_tc'][0]} and "
        f"{ns['short_tc'][1]} (short); vLLM {vl['headline_tc'][0]} and {vl['headline_tc'][1]} (shared), "
        f"{vl['short_tc'][0]} and {vl['short_tc'][1]} (short)" in f
    )
    g = s["gpu_census"]
    assert (
        g["slowed_by"] == ["sw_power_cap"] and g["one_sample_not_slowed"] == g["runs"]
    )
    assert f"in all {g['runs']} runs" in f
    gaps = []
    for k in WORK:
        for c in ("8", "32"):
            for o in ORDERS:
                a = s[k][c][o]["nanoserve_prefix"]["gpu"]["sm_mhz_mean_loaded"]
                b = s[k][c][o]["vllm"]["gpu"]["sm_mhz_mean_loaded"]
                gaps.append(abs(a / b - 1))
    assert f"within {100 * max(gaps):.1f}% of each other" in f


def test_the_prediction_is_unchanged_since_it_was_merged():
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)

    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")
    frozen = git("show", f"{FROZEN_AT}:docs/l4_tc_serve.md")
    assert frozen.returncode == 0, frozen.stderr
    assert DOC.read_text().startswith(frozen.stdout)
    assert "## Result" not in frozen.stdout
