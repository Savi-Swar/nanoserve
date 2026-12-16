"""The two-L4 tensor-parallel prediction (docs/tp_l4.md) and its scorer
(bench/tp_l4_summary.py), on synthetic session directories."""

from __future__ import annotations

import json
import pathlib
import re
import subprocess

import pytest

from bench import tp_l4_summary as tl

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "tp_l4.md"
REF = "82126eff3207"  # the rerun's pin (the first session ran a409f2c)
FIRST_REF = "a409f2c1e4b9"
SHA = REF + "0" * 28
ONE = {8: 130.0, 32: 470.0}  # one GPU, same engine, tokens/s
BEST = {8: 135.0, 32: 495.0}  # the compiled engine on one GPU
L4 = "GPU {i}: NVIDIA L4 (UUID: GPU-{i}aaaaaaa-0000-0000-0000-000000000000)"


def _runs(mean, c, n=3, errors=0, requests=None, tokens=None):
    # bench.compare's requests per run: 32 at concurrency 8, 64 at 32
    requests = tl.REQUESTS[c] if requests is None else requests
    tokens = requests * tl.MAX_TOKENS if tokens is None else tokens
    return [
        {
            "tokens_per_s": mean * (1 + d),
            "ttft_p50_ms": 200.0,
            "tpot_p50_ms": 50.0,
            "errors": errors,
            "requests": requests,
            "completion_tokens": tokens,
            # bench.compare's raw sample: an idle first sample of 300 MHz and
            # three of 2,000 (loaded mean 2,000, plain mean 1,575)
            "gpu_during": {
                "n": 4,
                "sm_mhz_min": 300.0,
                "sm_mhz_mean": 1575.0,
                "sm_mhz_max": 2000.0,
                "temp_c_max": 60.0,
                "power_w_mean": 70.0,
                "throttle_seen": [],
            },
        }
        for d in (-0.002, 0.0, 0.002)[:n]
    ]


def _cells(arms):
    return {"cells": [{"server": s, "concurrency": c, "runs": r} for s, c, r in arms]}


def _write(
    d: pathlib.Path,
    ratio=lambda c, o: 1.2,
    best=None,
    one=None,
    setup=None,
    steps=None,
    gpus=(L4.format(i=0), L4.format(i=1)),
    check=None,
    runs=None,
    best_runs=None,
):
    """A session directory: the two-GPU arm at ratio(c, order) times the
    one-GPU arm, the compiled engine at best[c]."""
    best, one = best or BEST, one or ONE
    d.mkdir(parents=True, exist_ok=True)
    w = lambda n, o: (d / n).write_text(json.dumps(o))  # noqa: E731
    w(
        "setup.result.json",
        {"sha": SHA, "dirty": "", "rc_checkout": 0, "rc_sync": 0, "rc_vllm": 0}
        | (setup or {}),
    )
    for n in tl.STEPS:
        w(f"{n}.result.json", {"rc": (steps or {}).get(n, 0)})
    (d / "tp_topo.log").write_text("\n".join(gpus) + "\n\tGPU0\tGPU1\nGPU0\t X \tPHB\n")
    w("tp_check.json", {
        "rows": 16, "rows_token_exact": 12, "first_divergence": 70, "control_mismatches": 0,
        "speedup": 1.2, "ranges_overlap": False, "exitcodes": [0, 0], "dtype": "torch.float16",
        "cpu_count": 8, "single_tok_s": {"mean": 250.0}, "tp_tok_s": {"mean": 300.0},
    } | (check or {}))  # fmt: skip
    for o in tl.ORDERS:
        arms = []
        for c in tl.CONCURRENCY:
            r = (runs or {}).get((c, o), {})
            arms.append(
                ("nanoserve/paged_fused", c, _runs(one[c], c, **r.get("one", {})))
            )
            arms.append(
                (
                    "nanoserve/paged_fused+tp2",
                    c,
                    _runs(one[c] * ratio(c, o), c, **r.get("tp", {})),
                )
            )
        if o == "tp_first":
            arms = arms[1::2] + arms[0::2]
        w(f"tp_{o}.json", _cells(arms))
    w(
        "tp_best_one.json",
        _cells(
            [
                (
                    "nanoserve/paged_fused_graph_compiled",
                    c,
                    _runs(best[c], c, **(best_runs or {})),
                )
                for c in tl.CONCURRENCY
            ]
        ),
    )
    w(
        "tp_stepprof.json",
        {
            "results": [
                {
                    "B": 8,
                    "ctx_tokens": 80,
                    "step_ms_mean": 60.0,
                    "cpu_ms_per_step": 40.0,
                    "tok_s": 133.0,
                }
            ]
        },
    )
    return d  # fmt: skip


def _sum(tmp_path, **kw):
    return tl.summarize(str(_write(tmp_path / "s", **kw)), REF)


def test_a_session_as_predicted_hits_every_item(tmp_path):
    s = _sum(tmp_path)
    assert {k: v["hit"] for k, v in s["items"].items()} == {
        str(i): True for i in range(1, 8)
    }
    assert s["row"]["row"] == "missed"
    c = s["session"]["cells"]
    assert c["8"]["one_first"]["tp_over_one"] == pytest.approx(1.2)
    assert c["32"]["tp_first"]["tp_over_best"] == pytest.approx(470 * 1.2 / 495)
    assert c["32"]["one_first"]["apart"] and c["32"]["best"]["mean"] == pytest.approx(
        495
    )
    assert s["session"]["stepprof"][0]["cpu_ms_per_step"] == 40.0


def test_at_1_70_of_the_best_one_gpu_figure_the_row_is_not_called(tmp_path):
    # the compiled engine (495) is the higher single-GPU figure at 32
    at = lambda r: lambda c, o: r * 495 / 470  # noqa: E731
    met = _sum(tmp_path / "a", ratio=at(1.70))
    assert met["row"]["row"] == "not called" and met["row"]["why"] == tl.NOT_CALLED
    assert not met["items"]["7"]["hit"]
    assert met["row"]["tp_over_best_one_c32"] == [pytest.approx(1.70)] * 2
    one_short = _sum(
        tmp_path / "b",
        ratio=lambda c, o: (1.69 if o == "tp_first" else 1.75) * 495 / 470,
    )
    assert one_short["row"]["row"] == "missed"


def test_the_divisor_is_the_higher_single_gpu_figure(tmp_path):
    # the same-engine arm above the compiled engine: it is the divisor
    s = _sum(tmp_path, one={8: 130.0, 32: 520.0}, ratio=lambda c, o: 1.70)
    assert s["row"] == {
        "row": "not called",
        "why": tl.NOT_CALLED,
        "tp_over_best_one_c32": [pytest.approx(1.70)] * 2,
    }
    s = _sum(
        tmp_path / "x",
        one={8: 130.0, 32: 520.0},
        best={8: 135.0, 32: 600.0},
        ratio=lambda c, o: 1.70,
    )
    assert s["row"]["row"] == "missed"


@pytest.mark.parametrize(
    "kw",
    [
        {"setup": {"dirty": " M x"}},
        {"setup": {"sha": "b" * 40}},
        {"setup": {"rc_vllm": 1}},
        {"steps": {"tp_check": 1}},
        {"steps": {"tp_best_one": 124}},
        {"gpus": (L4.format(i=0),)},
        {"gpus": (L4.format(i=0), L4.format(i=1).replace("L4", "T4"))},
        {"runs": {(32, "tp_first"): {"tp": {"errors": 1}}}},
        {"runs": {(8, "one_first"): {"one": {"tokens": 4000}}}},
        {"runs": {(8, "one_first"): {"tp": {"n": 2}}}},
        {"best_runs": {"errors": 1}},
        {"best_runs": {"n": 2}},
        {"best_runs": {"tokens": 4000}},
        # the first scorer's error: 32 requests at concurrency 32 is short
        {"runs": {(32, "tp_first"): {"one": {"requests": 32}}}},
        {"runs": {(8, "one_first"): {"tp": {"requests": 64}}}},
    ],
)
def test_a_bad_run_voids_the_row(tmp_path, kw):
    s = _sum(tmp_path, ratio=lambda c, o: 2.0, **kw)
    assert s["row"] == {"row": "void", "why": "the run or the TP check"}
    assert not s["items"]["1"]["hit"] and not s["items"]["7"]["hit"]


@pytest.mark.parametrize(
    "check",
    [
        {"control_mismatches": 1},
        {"rows": 15},
        {"exitcodes": [0, 1]},
        {"first_divergence": 0},
        {"dtype": "torch.float32"},
    ],
)
def test_a_bad_tp_check_voids_the_row(tmp_path, check):
    s = _sum(tmp_path, ratio=lambda c, o: 2.0, check=check)
    assert (
        s["row"]["row"] == "void"
        and s["items"]["1"]["hit"]
        and not s["items"]["2"]["hit"]
    )


def test_no_divergence_at_all_is_clean(tmp_path):
    assert _sum(tmp_path, check={"first_divergence": None})["items"]["2"]["hit"]


@pytest.mark.parametrize(
    "c, o, r, item",
    [
        (8, "one_first", 0.94, "4"),
        (8, "tp_first", 1.41, "4"),
        (32, "one_first", 0.99, "5"),
        (32, "tp_first", 1.46, "5"),
    ],
)
def test_items_4_and_5_need_each_order(tmp_path, c, o, r, item):
    s = _sum(tmp_path, ratio=lambda c_, o_: r if (c_, o_) == (c, o) else 1.2)
    assert not s["items"][item]["hit"]
    other = {"4": "5", "5": "4"}[item]
    assert s["items"][other]["hit"] and s["items"]["3"]["hit"]


def test_item_6_needs_each_order(tmp_path):
    # 470 * 1.0 / 495 = 0.949 in band; 470 * 0.88 / 495 = 0.836 under it
    s = _sum(tmp_path, ratio=lambda c, o: 0.88 if (c, o) == (32, "tp_first") else 1.0)
    assert s["items"]["6"]["got"][0] == pytest.approx(470 / 495)
    assert not s["items"]["6"]["hit"] and not s["items"]["5"]["hit"]


@pytest.mark.parametrize(
    "sp, hit", [(0.99, False), (1.00, True), (1.45, True), (1.46, False)]
)
def test_item_3_band(tmp_path, sp, hit):
    assert _sum(tmp_path, check={"speedup": sp})["items"]["3"]["hit"] is hit


def test_arms_by_server_name():
    assert tl.arm("nanoserve/paged_fused") == "one"
    assert tl.arm("nanoserve/paged_fused+tp2") == "tp"
    assert tl.arm("nanoserve/paged_fused_graph_compiled") == "best"
    assert tl.arm("vllm/cuda") is None and tl.arm("nanoserve/paged_fused+tp4") is None


def test_the_doc_quotes_the_scorer():
    d = " ".join(DOC.read_text().split())
    f = lambda b: f"{b[0]:.2f} to {b[1]:.2f}"  # noqa: E731
    assert f"speedup (two GPUs over one, batch 16): {f(tl.PRED_CHECK_SPEEDUP)}" in d
    assert f"concurrency 8: {f(tl.PRED_TP_OVER_ONE[8])}, in each order" in d
    assert f"concurrency 32: {f(tl.PRED_TP_OVER_ONE[32])}, in each order" in d
    assert f"at concurrency 32: {f(tl.PRED_TP_OVER_BEST_C32)}, in each order" in d
    assert f"at least {tl.TARGET:.2f} times the best single-GPU tokens/s" in d
    assert "the 1.7x row is missed" in d
    assert (
        "**From this session on, the row is measured on two L4s, not the earlier T4 setup.**"
        in d
    )
    assert "**about $2.5**" in d and "capped at $5 of free credit in total" in d
    rows = re.findall(
        r"^\| (\d) +\|", DOC.read_bytes()[:PREDICTION_BYTES].decode(), re.M
    )
    assert rows == [str(i) for i in range(1, 8)]


def test_the_wrapper_pins_the_part():
    from scripts import l4_tp as w

    assert w.REF == REF and w.PARTS == "tp_l4" and w.MODEL == "Qwen/Qwen2.5-7B-Instruct"
    doc = DOC.read_text()
    assert f"its pin `{FIRST_REF}`" in doc and f"pins `{REF}`" in doc

    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)

    if git("cat-file", "-e", REF).returncode:
        pytest.skip("shallow checkout")
    assert git("merge-base", "--is-ancestor", REF, "HEAD").returncode == 0
    assert "def tp_l4()" in git("show", f"{REF}:scripts/repro_t4.py").stdout
    # the rerun's pin changes only the topology step from the first's
    ran = (
        "scripts/repro_t4.py",
        "bench/compare.py",
        "bench/tp_check.py",
        "bench/stepprof.py",
        "server",
        "serve.py",
    )
    d = git("diff", "--numstat", FIRST_REF, REF, "--", *ran).stdout.split()
    assert d[2:] == ["scripts/repro_t4.py"] and d[1] == "1", d
    body = git("diff", "-U0", FIRST_REF, REF, "--", "scripts/repro_t4.py").stdout
    gone = [
        x for x in body.splitlines() if x.startswith("-") and not x.startswith("---")
    ]
    assert gone == [
        '-        "nvidia-smi -L && nvidia-smi topo -m && nproc && free -g",'
    ], gone
    assert git("merge-base", "--is-ancestor", FIRST_REF, REF).returncode == 0
    # nothing the session runs has changed since the pin, beyond the later
    # changes the 12-14 pin lists, each at its blob with its reason (the
    # multi-LoRA graph path, all under self.lora; the TP session served no
    # adapters)
    from tests.test_gprefill_default import LATER

    ran = (
        "scripts/repro_t4.py",
        "bench/compare.py",
        "bench/tp_check.py",
        "bench/stepprof.py",
        "server",
        "serve.py",
    )
    changed = git("diff", "--name-only", REF, "HEAD", "--", *ran).stdout.split()
    for f in changed:
        assert f in LATER, f"{f}: changed since the pin and not listed"
        blob = git("rev-parse", f"HEAD:{f}").stdout.strip()
        assert blob == LATER[f][0], f"{f}: changed since it was listed"


@pytest.mark.parametrize("r, apart", [(0.9, True), (1.0, False), (1.1, True)])
def test_apart_reads_the_run_ranges_both_ways(tmp_path, r, apart):
    s = _sum(tmp_path, ratio=lambda c, o: r)
    assert all(
        s["session"]["cells"][c][o]["apart"] is apart
        for c in ("8", "32")
        for o in tl.ORDERS
    )


def test_a_cell_is_the_mean_of_its_runs(tmp_path):
    # one slow run of three: the mean (447) is not the median (470)
    d = _write(tmp_path / "s")
    p = d / "tp_one_first.json"
    f = json.loads(p.read_text())
    for c in f["cells"]:
        if c["server"] == "nanoserve/paged_fused" and c["concurrency"] == 32:
            for r, v in zip(c["runs"], (400.0, 470.0, 471.0)):
                r["tokens_per_s"] = v
    p.write_text(json.dumps(f))
    s = tl.summarize(str(d), REF)["session"]["cells"]["32"]["one_first"]
    assert s["one"]["mean"] == pytest.approx(447.0)
    assert s["tp_over_one"] == pytest.approx(470 * 1.2 / 447.0)


def test_a_tie_of_ranges_is_not_apart(tmp_path):
    d = _write(tmp_path / "s")
    p = d / "tp_one_first.json"
    f = json.loads(p.read_text())
    for c in f["cells"]:
        if c["concurrency"] == 8:
            vals = (
                (100.0, 105.0, 110.0) if "+tp2" in c["server"] else (90.0, 95.0, 100.0)
            )
            for r, v in zip(c["runs"], vals):
                r["tokens_per_s"] = v
    p.write_text(json.dumps(f))
    x = tl.summarize(str(d), REF)["session"]["cells"]["8"]["one_first"]
    assert x["tp"]["min"] == x["one"]["max"] == 100.0 and x["apart"] is False


def test_the_clock_is_the_loaded_mean_of_gpu_0(tmp_path):
    x = _sum(tmp_path)["session"]["cells"]["32"]["tp_first"]
    assert x["tp"]["gpu0_mhz_loaded"] == pytest.approx(2000.0)
    assert x["one"]["gpu0_temp_c_max"] == 60.0


PREDICTION_BYTES = 5712
PREDICTION_SHA256 = "18a5567bbffd5ba758b9130f66fd728c1eedacb81d51745c2c741461e9dc053d"


def test_the_prediction_is_frozen_and_the_addendum_follows_it():
    import hashlib

    raw = DOC.read_bytes()
    assert hashlib.sha256(raw[:PREDICTION_BYTES]).hexdigest() == PREDICTION_SHA256
    add = " ".join(raw[PREDICTION_BYTES:].decode().split())
    assert add.startswith("## 2026-12-16: an addendum before the results")
    assert "`NANOSERVE_PREFILL_FIRST=0` and `NANOSERVE_SKIP_IDLE_STEP=0`" in add
    assert "**missed** stands" in add and "the row is **not called**" in add
    assert "must report 16 rows" in add and tl.CHECK_ROWS == 16


def test_the_rerun_addendum_follows_the_first():
    raw = DOC.read_text()
    first = raw.index("## 2026-12-16: an addendum before the results")
    second = raw.index("## 2026-12-16: the first session is void; one rerun")
    assert PREDICTION_BYTES <= first < second
    d = " ".join(raw[second:].split())
    assert "fc-01M9ZRB1KC52VRA7KS4EP8KAP3" in d and "returned **255**" in d
    assert f"pins `{REF}`" in d and "$1.54" in d and "about $3.1" in d


def test_the_requests_per_run_are_compares_default():
    from bench import compare

    a = compare.parse_args(["--workload", "short", "--concurrency", "8", "32"])
    assert a.requests is None  # the default the session ran
    assert tl.REQUESTS == {c: compare.default_requests(c) for c in tl.CONCURRENCY}
    for c in tl.CONCURRENCY:
        f = json.loads(
            (ROOT / "results" / "tp_l4" / "session" / "tp_one_first.json").read_text()
        )
        n = {x["concurrency"]: x["n_requests"] for x in f["cells"]}
        assert n[c] == tl.REQUESTS[c]


# --- 2026-12-16: the outcome -----------------------------------------------------

RES = ROOT / "results" / "tp_l4"
RERUN_PUSHED = "62dc7109a5964f83ab11fb436bb23e5c6df41970"


def test_the_doc_before_the_results_is_a_prefix():
    pushed = subprocess.run(
        ["git", "show", f"{RERUN_PUSHED}:docs/tp_l4.md"], cwd=ROOT, capture_output=True
    )
    if pushed.returncode:
        pytest.skip("shallow checkout")
    assert DOC.read_bytes().startswith(pushed.stdout) and len(pushed.stdout) > 7484


@pytest.mark.parametrize(
    "sub, ref, out",
    [
        ("session", REF, "summary.json"),
        ("session1", FIRST_REF, "summary_session1.json"),
    ],
)
def test_the_summaries_are_the_scorer_on_the_sessions(sub, ref, out):
    setup = json.loads((RES / sub / "setup.result.json").read_text())
    assert setup["sha"].startswith(ref) and not setup["dirty"]
    got = json.loads(json.dumps(tl.summarize(str(RES / sub), ref)))
    assert got == json.loads((RES / out).read_text())


def test_the_rerun_counts_and_the_first_is_void():
    s = json.loads((RES / "summary.json").read_text())
    assert all(v["hit"] for v in s["items"].values()) and len(s["items"]) == 7
    assert (
        s["row"]["row"] == "missed"
        and max(s["row"]["tp_over_best_one_c32"]) < tl.TARGET
    )
    s1 = json.loads((RES / "summary_session1.json").read_text())
    assert s1["row"]["row"] == "void" and not s1["items"]["1"]["hit"]
    assert s1["session"]["steps"]["tp_topo"] == 255 and s1["session"]["gpus"] == []
    # the first session's only failure is its topology step
    assert all(v == 0 for k, v in s1["session"]["steps"].items() if k != "tp_topo")
    assert "topo_rc=255" in s["session"]["topology"]


def test_the_outcome_states_what_the_files_show():
    s = json.loads((RES / "summary.json").read_text())["session"]
    s1 = json.loads((RES / "summary_session1.json").read_text())["session"]
    raw = DOC.read_text()
    d = " ".join(raw[raw.index("## 2026-12-16: the outcome") :].split())
    c, O = s["cells"], tl.ORDERS
    f3 = lambda k, key: [f"{c[k][o][key]:.3f}" for o in O]  # noqa: E731
    assert "fc-01MA06DMJTK4SSMQ6NGMA77B9D" in d and "Seven of seven." in d
    a, b = f3("32", "tp_over_best")
    assert f"{a} and {b} times the session's best single-GPU figure, not 1.70" in d
    a, b = f3("32", "tp_over_one")
    assert f"two GPUs are {a} and {b} times" in d
    a, b = f3("8", "tp_over_one")
    assert f"at concurrency 8, {a} and {b}" in d
    tp = [f"{c['32'][o]['tp']['mean']:.1f}" for o in O]
    assert (
        f"serve {tp[0]} and {tp[1]} tokens/s, against {c['32']['best']['mean']:.1f}"
        in d
    )
    assert all(c[k][o]["apart"] for k in ("8", "32") for o in O)
    chk = s["check"]
    assert f"{chk['tp_tok_s']:.1f} against {chk['single_tok_s']:.1f} tokens/s" in d
    assert chk["rows_token_exact"] == 16 and "all 16 rows token for token" in d
    sp = {(r["B"], r["ctx_tokens"]): r for r in s["stepprof"]}
    assert (
        f"{sp[(8, 80)]['step_ms_mean']:.1f} ms" in d
        and f"{sp[(32, 80)]['step_ms_mean']:.1f} ms" in d
    )
    assert (
        f"{sp[(8, 80)]['cpu_ms_per_step']:.1f} and {sp[(32, 80)]['cpu_ms_per_step']:.1f} ms"
        in d
    )
    t = [round(c["32"][o][a]["ttft_p50_ms"]) for o in O for a in ("tp", "one")]
    assert f"{t[0]} and {t[2]} ms against {t[1]} and {t[3]}" in d
    one = [c[k][o]["one"]["gpu0_mhz_loaded"] for k in ("8", "32") for o in O]
    two = [c[k][o]["tp"]["gpu0_mhz_loaded"] for k in ("8", "32") for o in O]
    assert (
        f"{min(one):,.0f} to {max(one):,.0f} MHz" in d
        and f"{min(two):,.0f} to {max(two):,.0f}" in d
    )
    c1 = s1["cells"]
    r1 = [f"{c1[k][o]['tp_over_one']:.3f}" for k in ("8", "32") for o in O]
    assert f"{r1[0]} and {r1[1]} at 8, {r1[2]} and {r1[3]} at 32" in d
    b1 = [f"{c1['32'][o]['tp_over_best']:.3f}" for o in O]
    assert (
        f"{b1[0]} and {b1[1]}" in d and f"the check {s1['check']['speedup']:.3f}" in d
    )
    # the first session lands on the same side of every band and of 1.70
    p1 = tl.predict(s1, FIRST_REF)
    assert all(p1[k]["hit"] for k in ("2", "3", "4", "5", "6"))
    assert (
        max(c1["32"][o]["tp"]["mean"] / tl.best_one(s1, "32", o) for o in O) < tl.TARGET
    )
    assert "$1.54 and $1.78" in d and "$3.32 of the $5 cap" in d


def test_the_readme_calls_the_row_missed():
    r = " ".join((ROOT / "README.md").read_text().split())
    assert (
        "**Tensor parallel at 7B on two L4s.** From here on the roadmap's row is measured on two L4s, not the earlier T4 setup"
        in r
    )
    assert "**The row is missed:**" in r and "hit seven of seven" in r
