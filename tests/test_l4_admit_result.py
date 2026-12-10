"""The admission run's result (docs/l4_admit.md#result): the bundle is the
pinned commit's, the prediction above it is the merged text, and every
verdict, table row and figure is recomputed from results/l4_admit."""

from __future__ import annotations

import json
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "l4_admit.md"
RUN = ROOT / "results" / "l4_admit"
FROZEN_AT = "bf35d8d6a677"  # the merge that published the prediction
PIN = "566ced7d6b07"  # the commit the run measured
CELLS = (("short", "short prompts"), ("shared-prefix", "shared prefix"))
SERVED = {"short": "short_tc", "shared-prefix": "headline_tc"}


def _j(name: str):
    return json.loads((RUN / name).read_text())


def prof() -> dict:
    return _j("admitprof.json")


def flat(text: str | None = None) -> str:
    return " ".join((text if text is not None else DOC.read_text()).split())


def result() -> str:
    return flat(DOC.read_text().split("## Result", 1)[1])


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)


def full_history():
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")


def summ() -> dict:
    return {
        (s["workload"], s["c"], s["prefill_first"]): s for s in prof()["burst_summary"]
    }


def split(path: str, B: int) -> dict:
    (r,) = [r for r in prof()["split"] if r["path"] == path and r["B"] == B]
    return r


def attn(r: dict) -> float:
    """The attention kernels' GPU time: the bench filed PyTorch's
    fmha_cutlassF kernel under GEMM (its marker 'cutlass')."""
    return sum(k["gpu_ms"] for k in r["top_kernels"] if "fmha" in k["kernel"])


def gemm(r: dict) -> float:
    return r["gemm_ms"] - attn(r)


def forward(r: dict) -> float:
    ph = r["phases_ms"]
    return ph.get("forward_eager", 0.0) + ph.get("forward_graph", 0.0)


def rest(r: dict) -> float:
    ph = r["phases_ms"]
    return r["other_ms"] + ph.get("sample", 0.0) + ph.get("rebuild", 0.0)


def pad(r: dict) -> tuple[int, int]:
    suf = [p - c for p, c in zip(r["prompt_tokens"], r["cached_tokens"])]
    return sum(suf), len(suf) * max(suf)


# --- the bundle and the freeze ------------------------------------------


def test_the_bundle_is_the_pinned_commit_clean_and_complete():
    setup, ap, done = (
        _j("setup.result.json"),
        _j("admitprof.result.json"),
        _j("done.result.json"),
    )
    assert setup["sha"].startswith(PIN) and setup["dirty"] == ""
    assert setup["rc_checkout"] == setup["rc_sync"] == 0
    assert (
        setup["model"] == "Qwen/Qwen2.5-7B-Instruct"
        and "NVIDIA L4" in setup["nvidia_smi"]
    )
    assert ap["rc"] == 0 and done == {
        "parts": ["admitprof"],
        "rc": {"admitprof": 0},
        "minutes": ap["minutes"],
    }
    assert ap["env"] == {"NANOSERVE_GRAPH_PREFILL": "1", "NANOSERVE_FUSED_ATTN": "3"}
    env = prof()["environment"]
    assert env["git"] == PIN[:7] and env["git_dirty"] is False
    assert (env["fused_attn"], env["graph_prefill"], env["engine"]) == (
        "3",
        "1",
        "paged_fused_graph_compiled",
    )
    # every measurement the ten predictions need is present
    p = prof()
    assert len(p["burst"]) == 40 and len(p["burst_summary"]) == 8
    assert sorted((r["path"], r["B"]) for r in p["split"]) == sorted(
        (a, b) for a in ("miss", "hit") for b in (1, 7, 31)
    )
    assert {"step_ms_median", "step_ms_min", "step_ms_max"} <= set(p["step_b1"])


def test_the_bursts_are_the_design_the_prediction_describes():
    p = prof()
    assert (
        p["args"]["spread_ms"],
        p["args"]["burst_reps"],
        p["args"]["burst_tokens"],
    ) == (15.0, 5, 16)
    for wl, _ in CELLS:
        for c in (8, 32):
            rows = [r for r in p["burst"] if (r["workload"], r["c"]) == (wl, c)]
            # five reps, both arms each; the untimed warm burst is not a row;
            # off first in even reps, on first in odd ones
            assert [(r["rep"], r["prefill_first"]) for r in rows] == [
                (k, f)
                for k in range(5)
                for f in ((False, True) if k % 2 == 0 else (True, False))
            ]
            assert all(
                r["statuses"] == ["done"] and len(r["ttft_ms"]) == c for r in rows
            )


def test_the_run_came_after_the_prediction_was_merged():
    full_history()
    import datetime

    merged = datetime.datetime.fromisoformat(
        git("show", "-s", "--format=%cI", FROZEN_AT).stdout.strip()
    )
    ran = datetime.datetime.fromisoformat(prof()["environment"]["date"])
    assert ran > merged


def test_the_pinned_code_is_the_reviewed_code():
    """Between the pin and the merge only the doc, tests and the wrapper
    changed, so the run executed the code the prediction describes."""
    full_history()
    files = git("diff", "--name-only", PIN, FROZEN_AT).stdout.split()
    assert files and all(
        f.startswith(("docs/", "tests/")) or f == "scripts/l4_admit.py" for f in files
    ), files
    ref = git("show", f"{FROZEN_AT}:scripts/l4_admit.py").stdout
    assert f'REF = "{PIN}"' in ref


def test_the_prediction_is_the_merged_text():
    full_history()
    merged = git("show", f"{FROZEN_AT}:docs/l4_admit.md").stdout
    assert merged and "## Result" not in merged
    assert DOC.read_text().startswith(merged)


# --- the score ------------------------------------------------------------


def verdicts() -> dict[str, tuple[str, bool]]:
    p, s = prof(), summ()
    off = [r for r in p["burst"] if not r["prefill_first"]]
    on = [r for r in p["burst"] if r["prefill_first"]]
    n1 = sum(1 for r in off if (r["steps_before_full"] or 0) >= 1)
    n2 = sum(1 for r in on if r["steps_before_full"] != 0)
    st = p["step_b1"]
    drops, apart = [], []
    for wl, _ in CELLS:
        for c in (8, 32):
            a, b = s[(wl, c, False)], s[(wl, c, True)]
            drops.append(a["ttft_p50_ms_mean"] - b["ttft_p50_ms_mean"])
            apart.append(b["ttft_p50_ms_max"] < a["ttft_p50_ms_min"])
    o = {
        (wl, c): s[(wl, c, False)]["ttft_p50_ms_mean"]
        for wl, _ in CELLS
        for c in (8, 32)
    }
    m = {B: split("miss", B)["admit_ms_median"] for B in (1, 7, 31)}
    h = {B: split("hit", B)["admit_ms_median"] for B in (1, 31)}
    fm = forward(split("miss", 31)) / split("miss", 31)["instrumented_ms"]
    fh = forward(split("hit", 31)) / split("hit", 31)["instrumented_ms"]
    g = split("hit", 31)["phases_ms"]["gather"]
    gs = gemm(split("miss", 31)) / split("miss", 31)["gpu_busy_ms"]
    mins = _j("admitprof.result.json")["minutes"]
    return {
        "1": (f"{n1} of 20", n1 >= 16),
        "2": (f"{n2} of 20", n2 == 0),
        "3": (
            f"{st['step_ms_median']:.1f} ms ({st['step_ms_min']:.1f}–{st['step_ms_max']:.1f})",
            54 <= st["step_ms_median"] <= 62,
        ),
        "4": (
            f"{min(drops):.1f} to {max(drops):.1f} ms, apart in all {sum(apart)}",
            all(40 <= d <= 70 for d in drops) and all(apart),
        ),
        "5": (
            f"{o[('short', 32)]:.1f}, {o[('short', 8)]:.1f}; "
            f"{o[('shared-prefix', 32)]:.1f}, {o[('shared-prefix', 8)]:.1f}",
            290 <= o[("short", 32)] <= 350
            and 180 <= o[("short", 8)] <= 230
            and 330 <= o[("shared-prefix", 32)] <= 400
            and 195 <= o[("shared-prefix", 8)] <= 250,
        ),
        "6": (
            f"{m[1]:.1f}, {m[7]:.1f}, {m[31]:.1f}",
            45 <= m[1] <= 75 and 60 <= m[7] <= 110 and 160 <= m[31] <= 240,
        ),
        "7": (
            f"{h[1]:.1f}, {h[31]:.1f}; {h[31]:.1f} > {m[31]:.1f}",
            50 <= h[1] <= 85 and 190 <= h[31] <= 280 and h[31] > m[31],
        ),
        "8": (
            f"{100 * fm:.1f}% and {100 * fh:.1f}%; gather {g:.1f} ms",
            fm >= 0.75 and fh >= 0.75 and g < 10,
        ),
        "9": (f"{100 * gs:.1f}%", gs >= 0.55),
        "10": (f"{mins:.1f} minutes", mins <= 15),
    }


def score_rows() -> list[str]:
    sec = (
        DOC.read_text()
        .split("<!-- l4-admit-score:start -->")[1]
        .split("<!-- l4-admit-score:end -->")[0]
    )
    return [line for line in sec.strip().splitlines()[2:]]


def test_every_verdict_and_measured_value_is_recomputed():
    v, rows = verdicts(), score_rows()
    assert [r.split(" | ")[0].strip("| ") for r in rows] == [
        str(i) for i in range(1, 11)
    ]
    for row in rows:
        cells = [c.strip() for c in row.strip("|").split("|")]
        meas, verdict = v[cells[0]]
        assert cells[2] == meas, (cells[0], cells[2], meas)
        assert cells[3] == ("hit" if verdict else "miss"), cells[0]
    missed = [k for k, (_, ok) in v.items() if not ok]
    assert v["2"][1] and v["4"][1] and "Items 2 and 4 hold" in result()
    assert missed == ["6", "8"]
    words = {2: "Two"}
    assert f"{words[len(missed)]} of ten missed." in result()


def test_the_predicted_column_is_the_prediction():
    sec = flat(
        DOC.read_text().split("## Prediction")[1].split("What the result decides")[0]
    )
    rows = score_rows()
    pairs = {
        "1": "at least 16 of the 20 bursts",
        "2": "none of the 20 bursts",
        "3": "54 to 62 ms",
        "4": "by 40 to 70 ms",
        "5": "290 to 350 ms at concurrency 32, 180 to 230 ms at 8",
        "6": "160 to 240 ms at B=31",
        "7": "190 to 280 ms at B=31",
        "8": "under 10 ms",
        "9": "at least 55% of the GPU time",
        "10": "within 15 minutes",
    }
    for row in rows:
        k = row.strip("|").split("|")[0].strip()
        assert pairs[k] in sec, k
    assert "330 to 400 ms at concurrency 32, 195 to 250 ms at 8" in sec


# --- the tables and the figures -------------------------------------------


def burst_rows() -> list[str]:
    s, out = summ(), []
    for wl, name in CELLS:
        for c in (8, 32):
            a, b = s[(wl, c, False)], s[(wl, c, True)]

            def f(x):
                return f"{x['ttft_p50_ms_mean']:.1f} ({x['ttft_p50_ms_min']:.1f}–{x['ttft_p50_ms_max']:.1f})"

            def pf(x):
                return ", ".join(
                    "[" + ", ".join(map(str, p)) + "]" for p in x["prefills"]
                )

            out.append(
                f"| {name} | {c} | {f(a)} | {f(b)} | "
                f"{a['ttft_p50_ms_mean'] - b['ttft_p50_ms_mean']:.1f} | {pf(a)} | {pf(b)} |"
            )
    return out


def split_rows() -> list[str]:
    out = []
    for r in prof()["split"]:
        g = r["phases_ms"].get("gather")
        out.append(
            f"| {r['path']} | {r['B']} | {r['admit_ms_median']:.1f} "
            f"({r['admit_ms_min']:.1f}–{r['admit_ms_max']:.1f}) | {forward(r):.1f} | "
            f"{'–' if g is None else f'{g:.1f}'} | {r['phases_ms']['kv_write']:.1f} | "
            f"{rest(r):.1f} | {r['gpu_busy_ms']:.1f} | {gemm(r):.1f} | {attn(r):.1f} |"
        )
    return out


def test_the_tables_are_the_run():
    text = DOC.read_text()
    for row in burst_rows() + split_rows():
        assert row in text, row


def test_the_rule_prose():
    s, f, st = summ(), result(), prof()["step_b1"]["step_ms_median"]
    off = [r for r in prof()["burst"] if not r["prefill_first"]]
    assert {r["steps_before_full"] for r in off} == {1}
    assert {len(r["prefills"]) for r in off} == {2}
    assert "every rule-off burst took one decode step between them" in f
    assert f"about the step's {st:.1f} ms in each cell" in f
    served = json.loads((ROOT / "results" / "l4_tc_serve" / "summary.json").read_text())

    def srv(wl, c):
        return [
            served[SERVED[wl]][str(c)][o]["nanoserve_prefix"]["ttft_p50_ms"]["mean"]
            for o in ("vllm_first", "nanoserve_first")
        ]

    within = [
        abs(s[(wl, 32, False)]["ttft_p50_ms_mean"] / x - 1)
        for wl, _ in CELLS
        for x in srv(wl, 32)
    ]
    assert max(within) < 0.05 and "within 5% of the served ones at concurrency 32" in f
    for wl, _ in CELLS:
        a = sorted(srv(wl, 32))
        assert (
            f"{s[(wl, 32, False)]['ttft_p50_ms_mean']:.1f} against {a[0]:.1f} and {a[1]:.1f}"
            in f
            or (
                f"{s[(wl, 32, False)]['ttft_p50_ms_mean']:.1f} against {a[1]:.1f} and {a[0]:.1f}"
                in f
            )
        )
    under = [
        1 - s[(wl, 8, False)]["ttft_p50_ms_mean"] / x
        for wl, _ in CELLS
        for x in srv(wl, 8)
    ]
    assert (
        f"{100 * min(under):.1f}% to {100 * max(under):.1f}% under them at concurrency 8"
        in f
    )


def test_the_prefill_prose():
    f = result()
    m, h = split("miss", 31), split("hit", 31)
    rm, pm = pad(m)
    rh, ph = pad(h)
    assert (
        f"hold {rm} tokens and the batch runs {pm} rows of them (31 × {pm // 31}), {100 * (1 - rm / pm):.1f}% pad"
        in f
    )
    assert (
        f"hold {rh} tokens in {ph} rows (31 × {ph // 31}), {100 * (1 - rh / ph):.1f}% pad"
        in f
    )

    def copies(r):
        ks = [
            k
            for k in r["top_kernels"]
            if "direct_copy" in k["kernel"] or "CatArray" in k["kernel"]
        ]
        return sum(k["gpu_ms"] for k in ks), sum(k["calls"] for k in ks)

    cm, ch = copies(m), copies(h)
    assert (
        f"{ch[0]:.1f} ms in copy kernels" in f
        and f"{ch[1]:.0f} calls, about ten per layer" in f
    )
    assert round(ch[1] / 28) == 10 and f"against {cm[0]:.1f} on the miss path" in f
    assert f"spends less on GEMMs ({gemm(h):.1f} ms" in f
    assert (
        f"{attn(h):.1f} ms of attention" in f
        and f"{h['phases_ms']['gather']:.1f} ms of gather" in f
    )
    assert f"{h['other_ms']:.1f} ms outside every timed phase" in f
    assert f"what else is in the {h['other_ms']:.1f} ms is not measured" in f
    # the bench's own GEMM share counted attention
    assert all(attn(r) > 0 for r in (m, h)) and all(
        r["attention_ms"] == 0 for r in prof()["split"]
    )
    assert (
        f"(as the bench reported it, {100 * m['gemm_ms'] / m['gpu_busy_ms']:.1f}%)" in f
    )
    from bench.admitprof import kernel_kind

    fmha = [k["kernel"] for k in h["top_kernels"] if "fmha" in k["kernel"]]
    assert fmha and all(kernel_kind(k) == "attention" for k in fmha)
    assert "The bench now files attention kernels first" in f

    def nonfwd(r):
        # the gather, the KV write and the table's Rest (the untimed time,
        # sampling and the fused-table rebuild): everything but the forward
        ph = r["phases_ms"]
        parts = ph.get("gather", 0) + ph["kv_write"] + rest(r)
        assert (
            abs(parts / r["instrumented_ms"] - (1 - forward(r) / r["instrumented_ms"]))
            < 1e-9
        )
        return parts / r["instrumented_ms"]

    assert (
        f"together are {100 * nonfwd(m):.1f}% of the miss admission and {100 * nonfwd(h):.1f}% of the hit one"
        in f
    )
    assert nonfwd(h) < 0.20 and "under the 20% the rule names" in f
    assert f"by {100 * (0.20 - nonfwd(h)):.1f} points on the hit path" in f
    # the margin against the clean admission's spread over its reps
    nf, tot = (
        (1 - forward(h) / h["instrumented_ms"]) * h["instrumented_ms"],
        h["instrumented_ms"],
    )
    span = h["admit_ms_max"] - h["admit_ms_min"]
    lo, hi = (nf - span) / (tot - span), (nf + span) / (tot + span)
    assert (
        f"five reps span {span:.1f} ms ({h['admit_ms_min']:.1f} to {h['admit_ms_max']:.1f})"
        in f
    )
    assert (
        f"the share would be {100 * lo:.1f}% to {100 * hi:.1f}%, which covers 20%" in f
    )
    assert lo < 0.20 < hi and h["reps"] == 5
    assert "rests on the rule as written, not on a measured gap" in f
    # item 9 against the top-twelve limit: every kernel outside the twelve
    # counted as attention filed under GEMM
    outside = m["gpu_busy_ms"] - sum(k["gpu_ms"] for k in m["top_kernels"])
    bound = (gemm(m) - outside) / m["gpu_busy_ms"]
    assert (
        f"has {outside:.1f} ms of kernels" in f
        and f"would still be {100 * bound:.1f}%" in f
    )
    assert bound >= 0.55
    fm, fh = forward(m) / m["instrumented_ms"], forward(h) / h["instrumented_ms"]
    assert f"({100 * fm:.1f}% and {100 * fh:.1f}% at B=31)" in f
    assert f"miss path's GPU time ({100 * gemm(m) / m['gpu_busy_ms']:.1f}%)" in f


def test_the_gpu_and_timing_lines():
    p, f = prof(), result()
    sha, date = _j("setup.result.json")["sha"], p["environment"]["date"]
    assert f"commit `{sha[:12]}` with a clean tree" in f
    d, hm = date[:10], date[11:16]
    assert f"run on {d} at {hm} UTC" in f and date.endswith("+00:00")
    gb, gs = p["gpu_burst"], p["gpu_split"]
    assert gb["throttle_seen"] == ["sw_power_cap"] and gb["throttle_share"] == 1.0
    assert f"in every one of the {gb['n']} samples during the bursts" in f
    k = round(gs["throttle_share"] * gs["n"])
    assert f"in {k} of the {gs['n']} during the split" in f
    assert (
        f"{gb['sm_mhz_mean']:,.0f} MHz on average during the bursts ({gb['sm_mhz_min']:.0f} to {gb['sm_mhz_max']:,.0f})"
        in f
    )
    sec = p["seconds"]
    assert (
        f"took {sec['total']:.0f} s, {sec['load']:.0f} of them loading the model" in f
    )
    assert f"ended {_j('admitprof.result.json')['minutes']:.1f} minutes after" in f
