"""The scope each README results row states is what its committed files hold.

tests/test_readme_numbers.py checks that every number has a source; it cannot
see a row that names no workload, or a sentence a later session overturned.
These pin the labels and dated sentences added after the 2026-12-30 audit:
the workload, model, engine and vLLM version of each row against the files'
own records, and the "since then" sentences against the later sessions.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text()
FLAT = " ".join(README.split())


def j(path: str):
    return json.loads((ROOT / path).read_text())


def row(start: str) -> str:
    (line,) = [x for x in README.splitlines() if x.startswith("| " + start)]
    return line


def cell_runs(path: str, server: str, conc: int) -> list[float]:
    (c,) = [
        c
        for c in j(path)["cells"]
        if c["server"] == server and c["concurrency"] == conc
    ]
    return [r["tokens_per_s"] for r in c["runs"]]


def test_the_ladder_row_states_its_load_and_its_rounding():
    r = row("Throughput, engine ladder")
    src = (ROOT / "scripts" / "gpu_run.py").read_text()
    i = src.index('"engine x rate sweep (fp16)"')
    sweep = " ".join(src[i : i + 600].split())
    assert '"--rates", "4", "8", "16", "--n", "32", "--max-tokens", "48"' in sweep
    assert (
        "open-loop Poisson arrivals, 32 requests of 48-token outputs, each "
        "engine's peak across 4, 8 and 16 req/s"
    ) in r
    assert "vLLM's version was not recorded" in r
    assert "the ratio is the lowest its rounded figures allow ([the ladder]" in r
    assert "the ladder paragraph says how its figures were rounded." in FLAT


def test_the_august_vllm_files_record_no_version():
    def keys(o):
        if isinstance(o, dict):
            for k, v in o.items():
                yield k
                yield from keys(v)
        elif isinstance(o, list):
            for v in o:
                yield from keys(v)

    for f in ("results/match.json", "results/vllm.json", "results/vllm_3B.json"):
        assert not [k for k in keys(j(f)) if "version" in k.lower()], f
        assert f"[{f}]({f})" in README
    assert "None of these August files records vLLM's version" in FLAT
    assert "vLLM's version was not recorded in those runs" in FLAT


def test_the_kernel_row_states_the_shape_and_which_batch_is_which():
    k = j("results/kernel_bench.json")
    rows = k["rows"]
    by = {x["batch"]: x["split_speedup"] for x in rows}
    assert min(by, key=by.get) == 1 and max(by, key=by.get) == 32
    assert (k["heads"], k["kv_heads"], k["head_dim"], k["seq_len"]) == (14, 2, 64, 2048)
    r = row("Decode-attention kernel")
    assert (
        "PyTorch SDPA, batch 1 to 32, 2048-token context, at 14 heads over 2 KV "
        "heads with head dimension 64 (Qwen2.5-0.5B's shape); the 4.4x is batch 1 "
        "and the 7.7x batch 32"
    ) in r


def test_the_speculation_and_ttft_rows_name_their_sessions():
    for f, git in (
        ("results/stepsplit_t4_vllm_first.json", "09cb0bb"),
        ("results/stepsplit_t4_nanoserve_first.json", "09cb0bb"),
        ("results/ttft_t4_vllm_first.json", "fad1652"),
        ("results/ttft_t4_nanoserve_first.json", "fad1652"),
        ("results/draftk/score_v2/draftk_score_t4_c1_vllm_first.json", None),
        ("results/draftk/score_v2/draftk_score_t4_c1_nanoserve_first.json", None),
    ):
        e = j(f)["environment"]
        assert e["workload"] == "grounded-edit" and e["max_tokens"] == 256, f
        assert e["vllm"] == "0.34.0" and e["model"] == "Qwen/Qwen2.5-1.5B-Instruct", f
        assert "Tesla T4" in e["gpu"], f
        if git:
            assert e["git"] == git, f
    commits = j("results/ttft_t4_kaggle_summary.json")["commit"]
    assert set(commits.values()) == {"09cb0bb", "fad1652"}
    assert j("results/ttft_t4_kaggle_summary.json")["platform"] == "kaggle"
    spec = row("Speculative decoding vs vLLM")
    assert (
        "the grounded-edit workload, copy-heavy passages of 282 to 319 tokens "
        "asked back with a rename, 256-token outputs; the `spec_graph` engine"
    ) in spec
    assert "| vLLM `0.34.0` with its own n-gram speculation, same session" in spec
    first = row("Time to first token at concurrency 1, on prompts neither")
    assert (
        "(Kaggle T4, Qwen2.5-1.5B-Instruct, grounded-edit, the `spec_graph` engine "
        "at commit `09cb0bb` against vLLM `0.34.0` with n-gram speculation, before "
        "the captured prefill existed; the earlier session of the row above)"
    ) in first
    warm = row("Time to first token at concurrency 1 after the admit fix")
    assert (
        "the same GPU, model, workload and engines as the row above, in the next "
        "Kaggle session, commits `09cb0bb` and `fad1652`"
    ) in warm
    assert "(same run)" not in README and "same session) |" not in warm


def test_the_short_prompt_rows_name_short_prompts_and_their_date():
    for f in (
        "results/gemv_c1/session/short_gemv_vllm_first.json",
        "results/gemv_c1/session/short_gemv_nanoserve_first.json",
        "results/tp_graph_l4/session/tpg_one_first.json",
        "results/tp_graph_l4/session/tpg_tp_first.json",
        "results/tp7b_gap/session/round_1.json",
        "results/tp7b_gap/replication/round_1.json",
    ):
        e = j(f)["environment"]
        assert e["workload"] == "short" and e["max_tokens"] == 128, f
    c1 = row("Concurrency 1 vs vLLM")
    assert "short prompts, 128-token outputs, 3 runs per cell, the engine's" in c1
    cells = j("results/gemv_c1/summary.json")["session"]["cells"]
    assert {
        v["runs"]
        for o in cells["1"].values()
        for v in o.values()
        if isinstance(v, dict) and "runs" in v
    } == {3}
    assert "fp16, short prompts, concurrency 32," in row("Tensor parallel, two GPUs")
    assert "fp16, short prompts, concurrency 32," in row("7B on two T4s vs vLLM")
    short = row("Short prompts vs vLLM")
    assert "the engine's defaults as of 2026-12-14, commit `fed90fd`," in short
    doc = (ROOT / "docs" / "fused_default.md").read_text()
    assert "The scored session ran once, on a Modal T4C4 at `fed90fd8bb57`" in doc
    assert "## 2026-12-14: the outcome" in doc


def test_the_later_short_prompt_cells_are_vllm_ahead_with_ranges_apart():
    """Row 20's "measured again under later defaults" cells, from the raw
    runs of the 2026-12-16 repeat: nanoserve's best run under vLLM's worst."""
    ns = "nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle"
    got = {}
    for order in ("vllm_first", "nanoserve_first"):
        f = f"results/ttft_repeat/session/short_gp_{order}.json"
        assert j(f)["environment"]["date"].startswith("2026-12-16")
        for conc in (8, 32):
            a, b = cell_runs(f, ns, conc), cell_runs(f, "vllm/cuda", conc)
            assert max(a) < min(b), (order, conc)
            got[(order, conc)] = (sum(a) / len(a)) / (sum(b) / len(b))
    shown = {k: f"{int(v * 1000) / 1000:.3f}" for k, v in got.items()}
    assert shown == {
        ("vllm_first", 8): "0.973",
        ("nanoserve_first", 8): "0.976",
        ("vllm_first", 32): "0.970",
        ("nanoserve_first", 32): "0.965",
    }
    assert (
        "Later sessions measured these cells again under later defaults: with the "
        "captured prefill, 0.973 and 0.976 at 8 and 0.970 and 0.965 at 32, vLLM "
        "still ahead with ranges apart"
    ) in row("Short prompts vs vLLM")


def test_the_limits_say_where_nanoserve_leads_now():
    cells = j("results/gemv_c1/summary.json")["session"]["cells"]
    for order in ("vllm_first", "nanoserve_first"):
        c = cells["1"][order]
        assert c["gemv"]["min"] > c["vllm"]["max"]  # leads at 1, ranges apart
        assert cells["8"][order]["gemv"]["max"] < cells["8"][order]["vllm"]["min"]
    assert (
        "Since then it leads at concurrency 1 with the T4 skinny-GEMM table "
        "(1.055x, ranges apart in both orders) and still trails at 8 and 32."
    ) in FLAT
    assert "leads only on shared-prefix serving" not in FLAT
    assert "The measured win stays 1.10x" not in FLAT
    assert (
        "The measured win then stayed 1.10x at shared-prefix serving, concurrency "
        "32 (a later session added 1.055x on short prompts at concurrency 1, the "
        "row at the top)"
    ) in FLAT


def test_the_target_bullet_labels_its_first_session_as_superseded():
    i = FLAT.index("- **Against vLLM, the target is not met.**")
    bullet = FLAT[i : i + 900]
    assert (
        "The next sentence is the stream-close session on grounded-edit (commit "
        "`09cb0bb`: `spec_graph` against vLLM with n-gram speculation, vLLM's draft "
        "length untuned and its repetition penalty on), and the tuned sessions "
        "later in this bullet supersede it. At concurrency 1 nanoserve is level"
    ) in bullet
    # that session ran before bench.compare started vLLM with plain greedy
    e = j("results/stepsplit_t4_vllm_first.json")["environment"]
    assert e["date"] < "2026-12-08" and "Until 2026-12-08 `bench.compare`" in FLAT


def test_the_scale_sentences_are_dated_and_point_at_december():
    assert "The percent-of-vLLM falls with scale" not in FLAT
    assert (
        "In those runs, of the engine as it was on 2026-08-31, the "
        "percent-of-vLLM fell with scale"
    ) in FLAT
    assert (
        "It does not describe the engine since: the December same-session rows at "
        "the top run from 95% to 1.055 times vLLM's tok/s at 1.5B on short prompts "
        "and 0.99x to 1.01x at 7B on an L4, and no 3B comparison has been run since"
    ) in FLAT
    # the 7B range covers both workloads at both concurrencies, in both orders
    s = j("results/l4_pack_attn/summary.json")
    ratios = [
        s[w][c][o]["d_vs_vllm"]["ratio"]
        for w in ("headline_pp", "short_pp")
        for c in ("8", "32")
        for o in ("vllm_first", "nanoserve_first")
    ]
    assert len(ratios) == 8
    assert [f"{int(x * 100) / 100:.2f}" for x in (min(ratios), max(ratios))] == [
        "0.99",
        "1.01",
    ]
    assert max(ratios[0:2] + ratios[4:6]) < 1  # concurrency 8: vLLM ahead
    assert "at concurrency 8, 0.99x on both workloads" in row("7B on one GPU vs vLLM")
    # the 1.5B range: the lowest short-prompt cell to the concurrency-1 lead
    cells = j("results/fused_default/summary.json")["session"]["cells"]
    low = min(
        cells[c][o]["default_over_vllm"]
        for c in ("1", "8", "32")
        for o in ("vllm_first", "nanoserve_first")
    )
    lead = j("results/gemv_c1/summary.json")["session"]["cells"]["1"]
    high = min(lead[o]["gemv_over_vllm"] for o in ("vllm_first", "nanoserve_first"))
    assert (int(low * 100), f"{int(high * 1000) / 1000:.3f}") == (95, "1.055")
    assert "95% to 1.055 times vLLM's tok/s at 1.5B on short prompts" in FLAT
    assert (
        "- **At 3B vLLM was well ahead in the one comparison made there, with the "
        "engine as it was on 2026-08-31; at 0.5B parity is not excluded.**"
    ) in FLAT
    assert "At 3B vLLM is well ahead" not in FLAT


def test_the_matched_run_spreads_are_rounded_outward():
    m = j("results/match.json")
    assert 29.5 < m["nanoserve"]["ci"] < 29.6 and 91.7 < m["vllm"]["ci"] < 91.8
    lo, hi = m["ratio_interval"]
    assert 0.71 < lo < 0.72 and 1.06 < hi < 1.07
    assert "543.8 ± 29.6 tok/s against vLLM's 631.1 ± 91.8" in FLAT
    assert FLAT.count("[0.71, 1.07]") == 2 and "[0.71, 1.06]" not in FLAT


def test_the_before_arm_of_the_fused_lead_is_rounded_up():
    a = j("results/plain_t4_summary.json")["vs_reference"]["shared"]
    a = [
        a["nanoserve_prefix"]["32"][o]["ratio"]
        for o in ("vllm_first", "nanoserve_first")
    ]
    b = j("results/repro_t4/summary.json")["headline"]["32"]
    b = [b[o]["ratio"] for o in ("vllm_first", "nanoserve_first")]
    assert all(1.04 < x <= 1.05 for x in a) and all(1.05 < x <= 1.06 for x in b)
    assert (
        "with fused attention off, at most 1.05x in one session and 1.06x in "
        "another (rounded up, as the arm the 1.10x is set against)"
    ) in row("Shared-prefix serving vs vLLM")


def test_the_7b_row_and_the_limits_give_one_verdict():
    words = "90% reached on one host, not replicated on a second"
    r = row("7B on two T4s vs vLLM")
    assert f"| **Not met: {words}: " in r and "Met on one host" not in README
    assert (
        "([the row's status]"
        "(docs/tp7b_gap.md#the-rows-status-2026-12-23-after-the-replication))"
    ) in r
    doc = (ROOT / "docs" / "tp7b_gap.md").read_text()
    assert "## The row's status (2026-12-23, after the replication)" in doc
    assert "counts as not met" in doc
    assert f"- **The 7B row is not met: {words}.**" in README


def test_the_ladder_ratios_are_the_lowest_their_rounded_inputs_allow():
    """results/summary.txt holds throughputs rounded to nearest, one decimal:
    each true value is within 0.05, so the lowest ratio to naive is
    (x - 0.05) / (naive + 0.05), floored at one decimal."""
    import math
    import re

    summary = (ROOT / "results" / "summary.txt").read_text()

    def tok(name: str) -> float:
        return float(re.search(rf"(?m)^\s+{name}\s+([\d.]+) tok/s", summary).group(1))

    naive = tok("naive")
    table = {
        "static batching": "static",
        "continuous batching": "continuous",
        "paged KV (gather + SDPA)": "paged",
        "paged KV + Triton kernel": "paged_fused",
        "continuous + Triton kernel": "continuous_fused",
        "**paged + kernel + CUDA graphs**": "paged_fused_graph",
    }
    for label, name in table.items():
        (line,) = [x for x in README.splitlines() if x.startswith(f"| {label} ")]
        low = math.floor((tok(name) - 0.05) / (naive + 0.05) * 10 + 1e-9) / 10
        assert line.split("|")[3].strip().strip("*") == f"{low:.1f}x", (label, low)
    assert "| **578.3 tok/s, 23.6x** |" in README
    assert "paged_fused_graph vs naive: 23.7x" in summary
    assert (
        "Figures from `results/summary.txt` were rounded to nearest by the "
        "original script, and the raw data was not kept. So each ratio to naive "
        "here is the lowest that the rounded throughputs allow, each taken at the "
        "far edge of its rounding (the script printed 23.7x for the last row)."
    ) in FLAT
    assert FLAT.count("rounded to nearest by the original script") == 1
