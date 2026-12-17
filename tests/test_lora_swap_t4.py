"""bench/lora_swap_t4_summary.py on hand-made sessions, the prediction doc
(docs/lora_swap_t4.md) against the scorer's bands, and the Kaggle script
(scripts/kaggle_lora_swap.py), read without running it."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re

import pytest

from bench import lora_study as ls
from bench import lora_swap_t4_summary as sw

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "lora_swap_t4.md"
SCRIPT = ROOT / "scripts" / "kaggle_lora_swap.py"
SHA = "a" * 40
RUNS = 10

# a session as predicted: base 1,060 tok/s, costs and gaps in their bands
COSTS = {
    "base": 0.0,
    "idle": 0.236,
    "mixed": 0.277,
    "hotswap": 0.29,
    "idle_k": 0.043,
    "mixed_k": 0.065,
}
GAPS = {"hotswap_k": 2.6, "hotswap_kt": 1.4, "hotswap_ka": 1.6, "hotswap_kat": 0.5}
HOST = {  # per-run seconds in load() and apply_pending()
    "mixed_k": (0.0, 0.010),
    "hotswap_k": (0.045, 0.010 + 15 * 0.0025),
    "hotswap_kt": (0.045, 0.010 + 15 * 0.0025),
    "hotswap_ka": (0.040, 0.010 + 15 * 0.0001),
    "hotswap_kat": (0.040, 0.010 + 15 * 0.0001),
}


def _tps(costs=None, gaps=None, run_gaps=None):
    costs = {**COSTS, **(costs or {})}
    gaps = {**GAPS, **(gaps or {})}
    base = 1060.0
    out = {}
    for c, k in costs.items():
        out[c] = [base * (1 - k)] * RUNS
    mk = out["mixed_k"]
    for arm, g in gaps.items():
        per = (run_gaps or {}).get(arm, [g] * RUNS)
        out[arm] = [m * (1 - p / 100) for m, p in zip(mk, per)]
    return out


def _session(tmp_path, *, tps=None, host=None, loads=15, args=None, drop=(), **kw):
    d = tmp_path / "out"
    d.mkdir(exist_ok=True)
    tps = tps or _tps()
    host = {**HOST, **(host or {})}
    base = sum(tps["base"]) / RUNS
    conds = {
        c: {
            "tok_s": xs,
            "mean": sum(xs) / len(xs),
            "cost_vs_base": 1 - (sum(xs) / len(xs)) / base,
            "decode_steps": {"graph": 127 * RUNS, "eager": 0},
        }
        for c, xs in tps.items()
    }
    gates = []
    for r in range(RUNS):
        for c in ls.rotation(sw.CONDITIONS, r):
            lo, ap = host.get(c, (0.0, 0.01 if c != "base" else 0.0))
            gates.append(
                {
                    "run": r,
                    "cond": c,
                    "gpu_during": {"sm_mhz_mean": 1100.0, "power_w_mean": 69.0},
                    "swap_host": {
                        "load_s": lo,
                        "loads": loads if c in sw.SWAP_ARMS else 0,
                        "apply_s": ap,
                        "applies": 127,
                        "load_thread": c.endswith("t"),
                        "async_copy": c in ("hotswap_ka", "hotswap_kat"),
                    },
                }
            )
    study = {
        "valid": True,
        "invalid_reason": None,
        "args": {**sw.ARGS, **(args or {})},
        "env": {
            "git": SHA[:12],
            "git_dirty": False,
            "graphs_captured": True,
            "lora_kernel_cfg": dict(sw.KERNEL_CFG),
            "row_gates": gates,
        },
        "swaps_per_run": 15,
        "conditions": conds,
    }
    files = {
        "setup.result.json": {
            "sha": SHA,
            "dirty": "",
            **{k: 0 for k in sw.SETUP_RCS},
        },
        "tests.result.json": {"rc": 0, "ok": True, "last": "99 passed"},
        "graphs.result.json": {"rc": kw.get("rc", 0)},
        sw.STUDY_JSON: study,
    }
    for name, v in files.items():
        if name not in drop:
            (d / name).write_text(json.dumps(v))
    return str(d)


def _score(tmp_path, **kw):
    return sw.summarize(_session(tmp_path, **kw), SHA[:12])


def test_a_session_as_predicted_hits_every_item(tmp_path):
    res = _score(tmp_path)
    assert {k: v["hit"] for k, v in res["items"].items()} == {
        str(i): True for i in range(1, 9)
    }
    assert res["row"]["row"] == "missed"
    g = res["session"]["gaps"]
    assert g["hotswap_k"]["mean"] == pytest.approx(2.6)
    assert g["hotswap_kat"]["runs"] == pytest.approx([0.5] * RUNS)
    ps = res["session"]["per_swap"]
    assert ps["hotswap_k"]["load_ms"] == pytest.approx(3.0)
    assert ps["hotswap_k"]["apply_ms"] == pytest.approx(2.5)
    assert ps["hotswap_ka"]["apply_ms"] == pytest.approx(0.1)
    assert res["clock"]["hotswap_kat"] == {"mhz": 1100.0, "power_w": 69.0}


def test_the_gap_is_paired_by_run_not_by_means(tmp_path):
    """A slow run 0 for every condition leaves the paired gap alone."""
    tps = _tps()
    for c in tps:
        tps[c][0] *= 0.9
    res = sw.summarize(_session(tmp_path, tps=tps), SHA[:12])
    for arm, g in GAPS.items():
        assert res["session"]["gaps"][arm]["mean"] == pytest.approx(g)


@pytest.mark.parametrize(
    "gap,hit", [(1.8 + 1e-9, True), (3.8 - 1e-9, True), (1.79, False), (3.81, False)]
)
def test_item_2_band_is_inclusive(tmp_path, gap, hit):
    gaps = {"hotswap_k": gap, "hotswap_kt": 0.5, "hotswap_ka": 0.5, "hotswap_kat": 0.2}
    res = _score(tmp_path, tps=_tps(gaps=gaps))
    assert res["items"]["2"]["hit"] is hit


@pytest.mark.parametrize("gap,hit", [(1.0 - 1e-9, True), (1.01, False)])
def test_item_3_at_most_one_point(tmp_path, gap, hit):
    res = _score(tmp_path, tps=_tps(gaps={"hotswap_kat": gap}))
    assert res["items"]["3"]["hit"] is hit


def test_item_3_needs_kat_below_k_in_every_run(tmp_path):
    per_k = [2.6] * RUNS
    per_kat = [0.5] * RUNS
    per_kat[7] = 2.7  # one run where the lever lost
    tps = _tps(run_gaps={"hotswap_k": per_k, "hotswap_kat": per_kat})
    res = _score(tmp_path, tps=tps)
    assert res["items"]["3"]["below_k_every_run"] is False
    assert res["items"]["3"]["hit"] is False


@pytest.mark.parametrize(
    "kt,ka,hit",
    [(2.2, 2.2, True), (2.21, 1.0, False), (1.0, 2.21, False), (1.0, 1.0, True)],
)
def test_item_4_needs_each_lever_by_04_points(tmp_path, kt, ka, hit):
    res = _score(tmp_path, tps=_tps(gaps={"hotswap_kt": kt, "hotswap_ka": ka}))
    assert res["items"]["4"]["hit"] is hit


@pytest.mark.parametrize(
    "k_apply,ka_apply,k_load,hit",
    [
        (1.0, 0.29, 1.0, True),
        (0.99, 0.1, 3.0, False),
        (2.0, 0.3 + 1e-9, 3.0, False),
        (2.0, 0.1, 8.0, True),
        (2.0, 0.1, 8.01, False),
        (2.0, 0.1, 0.99, False),
    ],
)
def test_item_5_per_swap_host_time(tmp_path, k_apply, ka_apply, k_load, hit):
    host = {
        "hotswap_k": (15 * k_load / 1e3, 0.010 + 15 * k_apply / 1e3),
        "hotswap_ka": (0.040, 0.010 + 15 * ka_apply / 1e3),
    }
    res = _score(tmp_path, host=host)
    assert res["items"]["5"]["hit"] is hit
    assert res["items"]["5"]["apply_k_ms"] == pytest.approx(k_apply)


@pytest.mark.parametrize(
    "mk,hit",
    [(0.045 + 1e-9, True), (0.085 - 1e-9, True), (0.0449, False), (0.0851, False)],
)
def test_item_6_band(tmp_path, mk, hit):
    res = _score(tmp_path, tps=_tps(costs={"mixed_k": mk}))
    assert res["items"]["6"]["hit"] is hit
    assert res["items"]["6"]["mixed_k"] == pytest.approx(mk)


def test_item_7_reads_both_arms_costs(tmp_path):
    res = _score(tmp_path)
    kt = 1 - (1 - 0.065) * (1 - 0.014)
    kat = 1 - (1 - 0.065) * (1 - 0.005)
    assert res["items"]["7"]["hotswap_kt"] == pytest.approx(kt)
    assert res["items"]["7"]["hotswap_kat"] == pytest.approx(kat)
    # mixed_k at 8.5% and a 1.2-point kt gap: kt past 9.5%
    res = _score(tmp_path, tps=_tps(costs={"mixed_k": 0.085}, gaps={"hotswap_kt": 1.2}))
    assert res["items"]["7"]["hit"] is False


@pytest.mark.parametrize(
    "mk,kat_gap,row",
    [(0.03, 1.0, "met"), (0.03, 2.2, "missed"), (0.05, 0.0, "missed")],
)
def test_the_row_needs_mixed_k_and_kat_under_5_pct(tmp_path, mk, kat_gap, row):
    res = _score(
        tmp_path, tps=_tps(costs={"mixed_k": mk}, gaps={"hotswap_kat": kat_gap})
    )
    assert res["row"]["row"] == row
    assert res["items"]["8"]["hit"] is (row == "missed")


@pytest.mark.parametrize(
    "name",
    ["setup.result.json", "tests.result.json", "graphs.result.json", sw.STUDY_JSON],
)
def test_a_missing_file_is_not_called_and_does_not_raise(tmp_path, name):
    res = _score(tmp_path, drop=(name,))
    assert res["items"]["1"]["hit"] is False
    assert res["row"]["row"] == "not called"


@pytest.mark.parametrize(
    "kw",
    [
        {"loads": 14},
        {"rc": 1},
        {"args": {"runs": 5}},
        {"args": {"swap_ab": False}},
        {"host": {"mixed_k": None}},
    ],
)
def test_a_session_not_as_written_is_not_called(tmp_path, kw):
    if kw.get("host", {}).get("mixed_k", 0) is None:
        d = _session(tmp_path)
        p = pathlib.Path(d) / sw.STUDY_JSON
        st = json.loads(p.read_text())
        for g in st["env"]["row_gates"]:
            if g["cond"] == "mixed_k":
                g.pop("swap_host")
        p.write_text(json.dumps(st))
        res = sw.summarize(d, SHA[:12])
    else:
        res = _score(tmp_path, **kw)
    assert res["items"]["1"]["hit"] is False
    assert res["row"]["row"] == "not called"


def test_a_short_tok_s_list_is_not_paired(tmp_path):
    tps = _tps()
    tps["hotswap_ka"] = tps["hotswap_ka"][:-1]
    res = _score(tmp_path, tps=tps)
    assert res["session"]["gaps"]["hotswap_ka"] is None
    assert res["items"]["1"]["checks"]["paired"] is False


def test_the_ref_must_prefix_the_setup_sha(tmp_path):
    d = _session(tmp_path)
    assert sw.summarize(d, "b" * 12)["items"]["1"]["checks"]["sha"] is False


def test_the_cli_writes_the_summary(tmp_path, capsys):
    d = _session(tmp_path)
    out = tmp_path / "s.json"
    assert sw.main([d, "--ref", SHA[:12], "--out", str(out)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["row"] == "missed"
    assert json.loads(out.read_text())["row"]["row"] == "missed"


# --- the doc ----------------------------------------------------------------


def _prediction() -> str:
    text = DOC.read_text()
    cut = text.find("\n## 2026-")  # the first dated addendum, if any
    return text if cut < 0 else text[:cut]


def test_the_docs_table_has_the_scorers_items():
    rows = re.findall(r"^\| (\d+) +\|", _prediction(), re.M)
    assert rows == [str(i) for i in range(1, 9)]


def test_the_doc_states_the_scorers_bands():
    flat = " ".join(_prediction().split())
    for s in (
        "makes 15 swaps and records 15 loads",
        "1.8 to 3.8 points",
        "at most 1.0 point, and below hotswap_k's in every run",
        "at least 0.4 points below hotswap_k's",
        "at least 1.0 ms per swap",
        "under 0.3 ms per swap",
        "1 to 8 ms per swap",
        "mixed_k's cost: 4.5% to 8.5%",
        "5.5% to 9.5%; hotswap_kat's cost: 4.5% to 9.0%",
        "| 8 | the row: missed",
        "mixed_k and hotswap_kat costs are both under 5.0%",
        "--batch 32 --runs 10",
        "This lever cannot meet the row on its own.",
    ):
        assert s in flat, s
    assert (sw.GAP_K, sw.GAP_KAT_MAX, sw.LEVER_MIN) == ((1.8, 3.8), 1.0, 0.4)
    assert (sw.APPLY_K_MIN, sw.APPLY_KA_UNDER, sw.LOAD_K) == (1.0, 0.3, (1.0, 8.0))
    assert (sw.MIXED_K, sw.KT, sw.KAT) == (
        (0.045, 0.085),
        (0.055, 0.095),
        (0.045, 0.09),
    )
    assert sw.TARGET == 0.05 and sw.SWAPS == 15


def test_the_docs_prior_gaps_are_the_committed_sessions():
    """'the last two sessions: 2.6 and 3.4', and 'trailed mixed_k by 2.2% to
    3.0%' in each of the kdef session's runs."""
    root = ROOT / "results"

    def gaps(path):
        c = json.loads(path.read_text())["conditions"]
        return [
            100 * (1 - h / m)
            for h, m in zip(c["hotswap_k"]["tok_s"], c["mixed_k"]["tok_s"])
        ]

    kdef = gaps(root / "lora_kdef_t4" / "session" / "lora_study_t4_kdef.json")
    graphs = gaps(root / "lora_graphs_t4" / "session" / "lora_study_t4_graphs.json")
    assert f"{sum(kdef) / len(kdef):.1f}" == "2.6"
    assert f"{sum(graphs) / len(graphs):.1f}" == "3.4"
    assert (f"{min(kdef):.1f}", f"{max(kdef):.1f}") == ("2.2", "3.0")
    # "about 7 to 9 ms of decode loop per swap": the mean extra seconds per
    # run over its 15 swaps, in each session
    for path in (
        root / "lora_kdef_t4" / "session" / "lora_study_t4_kdef.json",
        root / "lora_graphs_t4" / "session" / "lora_study_t4_graphs.json",
    ):
        d = json.loads(path.read_text())
        c = d["conditions"]
        assert d["swaps_per_run"] == 15
        ms = [
            1e3 * 4096 * (1 / h - 1 / m) / 15
            for h, m in zip(c["hotswap_k"]["tok_s"], c["mixed_k"]["tok_s"])
        ]
        assert 7.0 <= sum(ms) / len(ms) <= 9.0, ms
    assert "about 7 to 9 ms of decode loop per swap" in " ".join(_prediction().split())
    flat = " ".join(_prediction().split())
    assert "(the last two sessions: 2.6 and 3.4)" in flat
    assert "trailed mixed_k by 2.2% to 3.0%" in flat


# --- the script ---------------------------------------------------------------


def _consts() -> dict:
    spec = importlib.util.spec_from_file_location("kaggle_lora_swap", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return vars(mod)


def test_the_study_parses_the_scripts_args_as_the_scorer_wants():
    k = _consts()
    a = ls.parse_args([*k["GRAPHS_ARGS"].split(), "--out", "/x/y.json"])
    assert {key: getattr(a, key) for key in sw.ARGS} == sw.ARGS
    assert k["GRAPHS_JSON"] == sw.STUDY_JSON
    assert ls.conditions(a.kernel_ab, a.swap_ab) == sw.CONDITIONS
    assert (a.max_tokens - 1) // a.swap_every == sw.SWAPS


def test_the_script_runs_the_docs_tests_and_kernel_config():
    k = _consts()
    files = re.findall(r"tests/\S+\.py", k["TESTS"])
    assert files == [
        "tests/test_lora_graphs.py",
        "tests/test_lora_study.py",
        "tests/test_lora_delta.py",
        "tests/test_lora.py",
        "tests/test_lora_async_copy.py",
    ]
    flat = " ".join(_prediction().split())
    for f in files:
        assert f"`{f}`" in flat
        assert (ROOT / f).exists()
    assert k["KERNEL_CFG"] == sw.KERNEL_CFG
    assert k["SHA"] == "__SHA__"
    assert "kdef" not in SCRIPT.read_text()


def test_the_docs_other_figures_are_the_committed_sessions():
    root = ROOT / "results"
    kdef = json.loads(
        (root / "lora_kdef_t4" / "session" / "lora_study_t4_kdef.json").read_text()
    )
    graphs = json.loads(
        (root / "lora_graphs_t4" / "session" / "lora_study_t4_graphs.json").read_text()
    )
    c, g = kdef["conditions"], graphs["conditions"]
    pct = lambda r: f"{100 * r['cost_vs_base']:.1f}%"  # noqa: E731
    assert (pct(c["mixed_k"]), pct(c["hotswap_k"]), pct(c["idle_k"])) == (
        "6.5%",
        "9.0%",
        "4.3%",
    )
    assert pct(g["mixed_k"]) == "5.5%"
    # an adapter in fp16: its parameters times two bytes
    mb = 2 * kdef["env"]["lora_params_per_adapter"] / 1e6
    assert kdef["env"]["dtype"] == "torch.float16" and f"{mb:.1f}" == "8.7"
    assert 32 * 128 == 4096 and kdef["args"]["max_tokens"] == 128
    flat = " ".join(_prediction().split())
    for s in (
        "measured 6.5% with every row on a different adapter (mixed_k) and 9.0% while hot-swapping",
        "mixed_k was 6.5% and 5.5% in the last two sessions",
        "(idle_k) cost 4.3%",
        "about 8.7 MB",
        "15 swaps in a run of 4,096 tokens",
    ):
        assert s in flat, s


# --- the session and its outcome ---------------------------------------------

# the prediction is frozen once pushed: its byte length at the push, and the
# pushed text must be a byte prefix of the doc
PREDICTION_BYTES = 7750
PUSHED = "d15618136d3361e446d3f02c31d0c8d7fe9d7984"
RES = ROOT / "results" / "lora_swap_t4"


def test_the_pushed_prediction_is_a_prefix():
    import subprocess

    pushed = subprocess.run(
        ["git", "show", f"{PUSHED}:docs/lora_swap_t4.md"],
        capture_output=True,
        cwd=ROOT,
        check=True,
    )
    assert len(pushed.stdout) == PREDICTION_BYTES
    assert DOC.read_bytes()[:PREDICTION_BYTES] == pushed.stdout


def test_the_summary_is_the_scorer_on_the_session():
    setup = json.loads((RES / "session" / "setup.result.json").read_text())
    assert setup["sha"] == PUSHED and setup["dirty"] == ""
    got = json.loads(json.dumps(sw.summarize(str(RES / "session"), PUSHED[:12])))
    want = json.loads((RES / "summary.json").read_text())
    assert got == want


def _outcome() -> str:
    text = DOC.read_text()
    return " ".join(text[text.index("## 2026-12-17: the outcome") :].split())


def test_the_outcome_states_what_the_files_show():
    r = json.loads((RES / "summary.json").read_text())
    s, it = r["session"], r["items"]
    hits = {k: v["hit"] for k, v in it.items()}
    assert hits == {str(i): i != 5 for i in range(1, 9)}
    assert r["row"]["row"] == "missed"
    out = _outcome()
    f2 = lambda x: f"{x:.2f}"  # noqa: E731
    pct = lambda c: f"{100 * s['conditions'][c]['cost']:.2f}%"  # noqa: E731
    g = {a: s["gaps"][a] for a in sw.SWAP_ARMS}
    ps = s["per_swap"]
    kt_load = s["host"]["hotswap_kt"]["load_ms"] / sw.SWAPS
    kt_runs, kat_runs = g["hotswap_kt"]["runs"], g["hotswap_kat"]["runs"]
    clk = r["clock"]
    karms = ("idle_k", "mixed_k", *sw.SWAP_ARMS)
    mhz = [clk[c]["mhz"] for c in karms]
    pw = [clk[c]["power_w"] for c in karms]
    tests = json.loads((RES / "session" / "tests.result.json").read_text())
    log = json.loads((RES / "session" / "kernel.log").read_text())
    for s_ in (
        "Seven of eight items hit; the row is missed, as predicted.",
        f"passed {tests['last'].split()[0]} CUDA tests",
        f"It used {log[-1]['time'] / 3600:.2f} GPU-hours",
        f"hotswap_k's swap gap {f2(g['hotswap_k']['mean'])} points",
        f"hotswap_kat's swap gap {f2(g['hotswap_kat']['mean'])} points, below",
        f"hotswap_kt by {f2(it['4']['kt_below_k'])} points, hotswap_ka by "
        f"{f2(it['4']['ka_below_k'])}",
        f"hotswap_k {f2(ps['hotswap_k']['apply_ms'])} ms, hotswap_ka "
        f"{f2(ps['hotswap_ka']['apply_ms'])} ms (predicted under 0.3); load() "
        f"{f2(ps['hotswap_k']['load_ms'])} ms",
        f"mixed_k's cost {pct('mixed_k')}",
        f"hotswap_kt's cost {pct('hotswap_kt')}, hotswap_kat's {pct('hotswap_kat')}",
        f"`load()` spent {f2(ps['hotswap_k']['load_ms'])} ms per swap",
        f"blocking copy added {f2(ps['hotswap_k']['apply_ms'])} ms per swap",
        f"from {f2(g['hotswap_k']['mean'])} points to {f2(g['hotswap_kt']['mean'])}",
        f"({f2(kt_load)} ms per swap there)",
        f"took the gap to {f2(g['hotswap_ka']['mean'])}",
        f"decode-thread time to {f2(ps['hotswap_ka']['apply_ms'])} ms per swap",
        f"(hotswap_kat) left {f2(g['hotswap_kat']['mean'])} points",
        f"({f2(kt_runs[0])} and {f2(kt_runs[1])} points for hotswap_kt, "
        f"{f2(kat_runs[0])} and {f2(kat_runs[1])} for hotswap_kat)",
        f"hotswap_kat's gap is {f2(min(kat_runs[2:]))} to {f2(max(kat_runs[2:]))} points",
        f"(hotswap_kt, {pct('hotswap_kt')})",
        f"(hotswap_k, {pct('hotswap_k')})",
        f"mixed_k itself is {pct('mixed_k')}",
        f"(idle_k) cost {pct('idle_k')}",
        f"at {min(mhz):,.0f} to {max(mhz):,.0f} MHz against the plain model's "
        f"{clk['base']['mhz']:,.0f}",
        f"at {min(pw):.0f} to {max(pw):.0f} W against its {clk['base']['power_w']:.0f} W",
        f"which ran at {clk['mixed_k']['mhz']:,.0f} MHz, the same clock as hotswap_k "
        f"({clk['hotswap_k']['mhz']:,.0f})",
    ):
        assert s_ in out, s_
    up = [100 * (clk[c]["mhz"] / clk["mixed_k"]["mhz"] - 1) for c in sw.SWAP_ARMS[1:]]
    for s_ in (
        f"hotswap_kt at {clk['hotswap_kt']['mhz']:,.0f} MHz, hotswap_ka at "
        f"{clk['hotswap_ka']['mhz']:,.0f} and hotswap_kat at "
        f"{clk['hotswap_kat']['mhz']:,.0f}, {min(up):.1f}% to {max(up):.1f}% above it",
        f"hotswap_kt's {f2(g['hotswap_kt']['mean'])}-point and hotswap_kat's "
        f"{f2(g['hotswap_kat']['mean'])}-point gaps",
    ):
        assert s_ in out, s_
    assert min(kt_runs[:2]) > max(kt_runs[2:]) and min(kat_runs[:2]) > max(kat_runs[2:])
    assert all(
        a < b for a, b in zip(kat_runs, g["hotswap_k"]["runs"])
    )  # "below hotswap_k's in all ten runs"


# --- from Verifier 2's surviving mutants (PR 93) -------------------------------


def test_item_7_misses_when_kat_is_outside_its_band(tmp_path):
    # mixed_k 6.5%, a 3-point kat gap: kat at 9.3%, past 9.0%; kt in band
    res = _score(tmp_path, tps=_tps(gaps={"hotswap_kat": 3.0, "hotswap_k": 3.5}))
    assert sw.KT[0] <= res["items"]["7"]["hotswap_kt"] <= sw.KT[1]
    assert res["items"]["7"]["hotswap_kat"] > sw.KAT[1]
    assert res["items"]["7"]["hit"] is False


@pytest.mark.parametrize(
    "mk,kat,want",
    [(0.05, 0.04, "missed"), (0.04, 0.05, "missed"), (0.0499, 0.0499, "met")],
)
def test_the_row_is_strictly_under_5_pct(mk, kat, want):
    s = {"conditions": {"mixed_k": {"cost": mk}, "hotswap_kat": {"cost": kat}}}
    assert sw.row(s, {"hit": True})["row"] == want


def _edit(d, name, fn):
    p = pathlib.Path(d) / name
    v = json.loads(p.read_text())
    fn(v)
    p.write_text(json.dumps(v))


def test_a_dirty_setup_fails_item_1(tmp_path):
    d = _session(tmp_path)
    _edit(d, "setup.result.json", lambda v: v.update(dirty=" M server/lora.py"))
    res = sw.summarize(d, SHA[:12])
    assert res["items"]["1"]["checks"]["clean"] is False
    assert res["row"]["row"] == "not called"


@pytest.mark.parametrize("how", ["duplicate", "missing"])
def test_runs_out_of_order_make_host_none_and_fail_item_1(tmp_path, how):
    d = _session(tmp_path)

    def bend(v):
        gates = v["env"]["row_gates"]
        mk = [g for g in gates if g["cond"] == "mixed_k"]
        if how == "duplicate":
            mk[3]["run"] = 2  # runs 0,1,2,2,4,...: still ten records
        else:
            gates.remove(mk[3])

    _edit(d, sw.STUDY_JSON, bend)
    res = sw.summarize(d, SHA[:12])
    assert res["session"]["host"]["mixed_k"] is None
    assert res["items"]["1"]["checks"]["swaps"] is False
    assert res["row"]["row"] == "not called"


def test_another_kernel_config_fails_item_1(tmp_path):
    d = _session(tmp_path)
    _edit(
        d,
        sw.STUDY_JSON,
        lambda v: v["env"]["lora_kernel_cfg"].update(num_warps=8),
    )
    res = sw.summarize(d, SHA[:12])
    assert res["items"]["1"]["checks"]["as_written"] is False
    assert res["row"]["row"] == "not called"


def test_a_zero_tok_s_run_is_not_paired(tmp_path):
    tps = _tps()
    tps["hotswap_ka"][4] = 0.0
    res = _score(tmp_path, tps=tps)
    assert res["session"]["gaps"]["hotswap_ka"] is None
    assert res["items"]["1"]["checks"]["paired"] is False
    assert res["row"]["row"] == "not called"
