"""bench/lora_qkv_t4_summary.py on hand-made sessions, the prediction doc
(docs/lora_qkv_t4.md) against the scorer's bands and the committed files its
figures come from, and the Kaggle script (scripts/kaggle_lora_qkv.py), read
without running it."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re

import pytest

from bench import lora_qkv_t4_summary as qs
from bench import lora_study as ls

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "lora_qkv_t4.md"
SCRIPT = ROOT / "scripts" / "kaggle_lora_qkv.py"
PROFILE = ROOT / "results" / "lora_qkv_profile_t4" / "session"
SHA = "b" * 40
RUNS = 14
BASE = 1100.0

# a session as predicted: costs, paired gains and clocks inside their bands
COSTS = {
    "base": 0.0,
    "idle": 0.236,
    "mixed": 0.277,
    "hotswap": 0.29,
    "idle_k": 0.035,
    "mixed_k": 0.055,
    "hotswap_k": 0.083,
    "hotswap_kt": 0.062,
    "hotswap_ka": 0.077,
    "hotswap_kat": 0.059,
}
# x over y, points, the same in every run unless run_gains says otherwise
GAINS = {
    "idle_ks": ("idle_k", 3.5),
    "mixed_kq": ("mixed_k", 0.6),
    "hotswap_kq": ("hotswap_k", 0.6),
    "hotswap_katq": ("hotswap_kat", 0.6),
}
MHZ = {"base": 1295.0, "idle_ks": 1290.0, "mixed_k": 1185.0, "mixed_kq": 1190.0}


def _tps(costs=None, gains=None, run_gains=None):
    costs = {**COSTS, **(costs or {})}
    out = {c: [BASE * (1 - k)] * RUNS for c, k in costs.items()}
    for x, (y, g) in {**GAINS, **(gains or {})}.items():
        per = (run_gains or {}).get(x, [g] * RUNS)
        out[x] = [b * (1 + p / 100) for b, p in zip(out[y], per)]
    return out


def _session(
    tmp_path,
    *,
    tps=None,
    mhz=None,
    loads=15,
    args=None,
    cfg=None,
    conds=None,
    drop=(),
    rc=0,
):
    d = tmp_path / "out"
    d.mkdir(exist_ok=True)
    tps = tps or _tps()
    mhz = {**MHZ, **(mhz or {})}
    base = sum(tps["base"]) / RUNS
    rows = {}
    for c, xs in tps.items():
        q = 28 * 6 if c in qs.FUSED_ARMS else 0
        rows[c] = {
            "tok_s": xs,
            "mean": sum(xs) / len(xs),
            "cost_vs_base": 1 - (sum(xs) / len(xs)) / base,
            "decode_steps": {
                "graph": 127 * RUNS,
                "eager": 0,
                "alt": 127 * RUNS if c == "idle_ks" else 0,
            },
            "delta_launches": {
                "kernel": 0,
                "reference": 0,
                "qkv": q,
                "qkv_reference": 0,
            },
        }
        rows[c].update((conds or {}).get(c, {}))
    gates = []
    for r in range(RUNS):
        for c in ls.rotation(qs.CONDITIONS, r):
            m = mhz.get(c, 1190.0)
            gates.append(
                {
                    "run": r,
                    "cond": c,
                    "gpu_during": {
                        "sm_mhz_mean": (m or 1190.0) - 20,
                        "power_w_mean": 66.0,
                    },
                    "gpu_timed": None
                    if m is None
                    else {"sm_mhz_mean": m, "power_w_mean": 68.0},
                    "swap_host": {
                        "load_s": 0.04 if c in qs.SWAPPING else 0.0,
                        "loads": (
                            loads.get(c, 15) if isinstance(loads, dict) else loads
                        )
                        if c in qs.SWAPPING
                        else 0,
                        "apply_s": 0.01,
                        "applies": 127,
                    },
                }
            )
    study = {
        "valid": True,
        "invalid_reason": None,
        "args": {**qs.ARGS, **(args or {})},
        "env": {
            "git": SHA[:12],
            "git_dirty": False,
            "graphs_captured": True,
            "lora_kernel_cfg": dict(qs.KERNEL_CFG),
            "lora_qkv_cfg": {**qs.QKV_CFG, **(cfg or {})},
            "row_gates": gates,
        },
        "swaps_per_run": 15,
        "conditions": rows,
    }
    files = {
        "setup.result.json": {"sha": SHA, "dirty": "", **{k: 0 for k in qs.SETUP_RCS}},
        "tests.result.json": {"rc": 0, "ok": True, "last": "150 passed"},
        "graphs.result.json": {"rc": rc},
        qs.STUDY_JSON: study,
    }
    for name, v in files.items():
        if name not in drop:
            (d / name).write_text(json.dumps(v))
    return str(d)


def _score(tmp_path, **kw):
    return qs.summarize(_session(tmp_path, **kw), SHA[:12])


def _hits(res):
    return {k: v["hit"] for k, v in res["items"].items()}


def test_a_session_as_predicted_hits_every_item(tmp_path):
    res = _score(tmp_path)
    assert _hits(res) == {str(i): True for i in range(1, 8)}, res["items"]["1"]
    assert res["row"]["row"] == "missed"  # hotswap_katq at 5.3%
    s = res["session"]
    assert s["gains"]["mixed_kq/mixed_k"]["mean"] == pytest.approx(0.6)
    # per MHz: 1.006 * 1185 / 1190 - 1
    assert s["gains_per_mhz"]["mixed_kq/mixed_k"]["mean"] == pytest.approx(
        100 * (1.006 * 1185 / 1190 - 1)
    )
    assert res["clock"]["idle_ks"]["timed_mhz"] == 1290.0


def test_the_row_is_met_only_with_both_under_five(tmp_path):
    met = _score(tmp_path, tps=_tps(costs={"mixed_k": 0.05, "hotswap_kat": 0.052}))
    assert met["row"]["row"] == "met" and not met["items"]["7"]["hit"]
    # hotswap_katq exactly at 5.0%: missed
    tp = _tps(costs={"mixed_k": 0.05})
    kat = tp["hotswap_kat"]
    tp["hotswap_katq"] = [BASE * 0.95] * RUNS
    assert kat  # the pairing still has its partner
    assert _score(tmp_path, tps=tp)["row"]["row"] == "missed"
    assert _score(tmp_path, rc=1)["row"]["row"] == "not called"


@pytest.mark.parametrize(
    "kw, check",
    [
        ({"rc": 1}, "rc"),
        ({"drop": (qs.STUDY_JSON,)}, "file"),
        ({"args": {"runs": 10}}, "as_written"),
        ({"args": {"only": "mixed_kq"}}, "as_written"),
        ({"cfg": {"block_k": 256}}, "as_written"),
        ({"loads": 14}, "swaps"),
        ({"mhz": {"mixed_kq": None}}, "clock"),
        (
            {"conds": {"mixed_kq": {"delta_launches": {"qkv": 0, "qkv_reference": 0}}}},
            "fused",
        ),
        (
            {"conds": {"mixed_k": {"delta_launches": {"qkv": 3, "qkv_reference": 0}}}},
            "fused",
        ),
        (
            {
                "conds": {
                    "hotswap_kq": {"delta_launches": {"qkv": 9, "qkv_reference": 1}}
                }
            },
            "fused",
        ),
        (
            {
                "conds": {
                    "idle_ks": {
                        "decode_steps": {"graph": 1778, "eager": 0, "alt": 1777}
                    }
                }
            },
            "skip",
        ),
    ],
)
def test_item_1_checks_each_part(tmp_path, kw, check):
    res = _score(tmp_path, **kw)
    one = res["items"]["1"]
    assert not one["hit"] and not one["checks"][check], one["checks"]
    assert res["row"]["row"] == "not called"


def test_a_missing_condition_fails_item_1(tmp_path):
    tp = _tps()
    del tp["hotswap_kq"]
    res = _score(tmp_path, tps=tp)
    assert not res["items"]["1"]["checks"]["conditions"]


@pytest.mark.parametrize(
    "kw, item",
    [
        # item 2: idle_ks's cost, its gain band, a run without a gain
        ({"tps": _tps(gains={"idle_ks": ("idle_k", 1.9)})}, "2"),
        ({"tps": _tps(gains={"idle_ks": ("idle_k", 5.6)})}, "2"),
        (
            {"tps": _tps(run_gains={"idle_ks": [4.0] * 13 + [-0.1]})},
            "2",
        ),
        ({"tps": _tps(costs={"idle_k": 0.05})}, "2"),  # idle_ks at 1.7%
        # item 3: the gain's band and its positive runs
        ({"tps": _tps(gains={"mixed_kq": ("mixed_k", 0.19)})}, "3"),
        ({"tps": _tps(gains={"mixed_kq": ("mixed_k", 1.51)})}, "3"),
        ({"tps": _tps(run_gains={"mixed_kq": [1.0] * 9 + [-0.1] * 5})}, "3"),
        # item 4: mixed_kq's cost
        ({"tps": _tps(costs={"mixed_k": 0.068})}, "4"),
        ({"tps": _tps(costs={"mixed_k": 0.043})}, "4"),
        # item 5: the swap gain and hotswap_katq's cost
        ({"tps": _tps(gains={"hotswap_katq": ("hotswap_kat", -0.1)})}, "5"),
        ({"tps": _tps(gains={"hotswap_katq": ("hotswap_kat", 1.6)})}, "5"),
        ({"tps": _tps(costs={"hotswap_kat": 0.073})}, "5"),
        # item 6: each clock bound
        ({"mhz": {"idle_ks": 1295.0 - 25.5}}, "6"),
        ({"mhz": {"idle_ks": 1295.0 + 25.5}}, "6"),
        ({"mhz": {"mixed_kq": 1185.0 + 30.5}}, "6"),
        ({"mhz": {"mixed_kq": 1185.0 - 30.5}}, "6"),
        # the gain is gone per MHz: 0.6 points at a 0.6% higher clock
        ({"mhz": {"mixed_kq": 1185.0 * 1.006}}, "6"),
    ],
)
def test_each_band_edge_misses_its_item(tmp_path, kw, item):
    hits = _hits(_score(tmp_path, **kw))
    assert not hits[item], hits
    assert hits["1"]


def test_band_edges_are_inclusive(tmp_path):
    hits = _hits(
        _score(
            tmp_path,
            # idle_k at 2.0%, so idle_ks at the gain's lower edge stays in
            # its cost band
            tps=_tps(
                costs={"idle_k": 0.02},
                gains={
                    "mixed_kq": ("mixed_k", 1.5 - 1e-9),
                    "idle_ks": ("idle_k", 2.0 + 1e-9),
                },
            ),
            mhz={"idle_ks": 1295.0 - 25.0, "mixed_kq": 1185.0 + 30.0},
        )
    )
    assert hits["2"] and hits["3"]
    # 10 of 14 positive is enough for item 3
    hits = _hits(
        _score(tmp_path, tps=_tps(run_gains={"mixed_kq": [1.0] * 10 + [-0.1] * 4}))
    )
    assert hits["3"]


def test_unequal_run_records_leave_the_clock_unknown():
    study = {
        "args": {"runs": 2},
        "env": {
            "row_gates": [
                {"run": 0, "cond": "a", "gpu_timed": {"sm_mhz_mean": 1000.0}},
                {"run": 0, "cond": "a", "gpu_timed": {"sm_mhz_mean": 1000.0}},
                {"run": 0, "cond": "b", "gpu_timed": {"sm_mhz_mean": 1000.0}},
                {"run": 1, "cond": "b", "gpu_timed": {"sm_mhz_mean": 1010.0}},
                {"run": 0, "cond": "c", "gpu_timed": None},
                {"run": 1, "cond": "c", "gpu_timed": {"sm_mhz_mean": 1.0}},
            ]
        },
    }
    assert qs.timed_clocks(study) == {"a": None, "b": [1000.0, 1010.0], "c": None}


def test_gain_pairs_by_run():
    tps = {"x": [101.0, 99.0], "y": [100.0, 100.0]}
    g = qs.gain(tps, "x", "y")
    assert g["runs"] == pytest.approx([1.0, -1.0]) and g["mean"] == pytest.approx(0.0)
    m = qs.gain(tps, "x", "y", {"x": [101.0, 99.0], "y": [100.0, 100.0]})
    assert m["runs"] == pytest.approx([0.0, 0.0])
    assert qs.gain(tps, "x", "z") is None
    assert qs.gain(tps, "x", "y", {"x": [1.0, 1.0]}) is None


# --- the doc ------------------------------------------------------------------


def _prediction() -> str:
    return DOC.read_bytes()[:PREDICTION_BYTES].decode()


def _flat() -> str:
    return " ".join(_prediction().split())


def test_the_docs_table_has_the_scorers_items():
    items = re.findall(r"^\| (\d+) +\|", _prediction(), re.M)
    assert items == [str(i) for i in range(1, 8)]


def test_the_doc_states_the_scorers_bands():
    flat = _flat()
    for text in (
        "idle_ks's cost is -1.0% to 1.0%",
        "its paired gain over idle_k is 2.0 to 5.5 points and positive in all 14 runs",
        "mixed_kq's paired gain over mixed_k is 0.2 to 1.5 points and positive in at "
        "least 10 of the 14 runs",
        "mixed_kq's cost: 3.8% to 6.0%",
        "hotswap_katq's paired gain over hotswap_kat is 0.0 to 1.5 points, and its "
        "cost is 4.0% to 6.6%",
        "idle_ks's timed clock is within 25 MHz of base's",
        "mixed_kq's timed clock is within 30 MHz of mixed_k's",
        "per-MHz paired gain over mixed_k is at least 0.1 points",
        "| 7 | the row: missed |",
        "the mixed_kq and hotswap_katq costs are both under 5.0%",
        "--fixed-ab --batch 32 --runs 14`",
    ):
        assert text in flat, text
    assert qs.IDLE_KS == (-0.010, 0.010) and qs.SKIP_GAIN == (2.0, 5.5)
    assert qs.FUSE_GAIN == (0.2, 1.5) and qs.FUSE_POSITIVE == 10
    assert qs.MIXED_KQ == (0.038, 0.060) and qs.SWAP_GAIN == (0.0, 1.5)
    assert qs.KATQ == (0.040, 0.066) and qs.TARGET == 0.05
    assert (qs.SKIP_CLOCK, qs.FUSE_CLOCK, qs.FUSE_PER_MHZ) == (25.0, 30.0, 0.1)
    assert qs.ARGS["runs"] == RUNS


def test_the_docs_prior_costs_are_the_last_session():
    s = json.loads((ROOT / "results" / "lora_swap_t4" / "summary.json").read_text())
    c = s["session"]["conditions"]
    got = {
        k: f"{100 * c[k]['cost']:.2f}%" for k in ("idle_k", "mixed_k", "hotswap_kat")
    }
    assert got == {"idle_k": "3.52%", "mixed_k": "5.49%", "hotswap_kat": "5.86%"}
    base = c["base"]["mean"]
    assert f"{base:,.1f}" == "1,118.9"
    flat = _flat()
    for k, v in got.items():
        assert re.search(rf"{k} \([^)]*\) +\| {re.escape(v)} \|", flat), (k, v)
    assert "against the plain model's 1,118.9 tokens/s" in flat
    # the base step and the shares the doc derives from it
    step = 32 / base * 1e3
    assert f"{step:.1f}" == "28.6"
    assert "The base step is about 28.6 ms (batch 32 / 1,118.9 tokens/s)" in flat


def _profile():
    d = json.loads((PROFILE / "lora_qkv_profile_t4.json").read_text())
    return d, {(c["M"], c["rows"]): c for c in d["cells"]}


def test_the_docs_profile_figures_are_the_committed_session():
    d, cells = _profile()
    assert d["env"]["gpu"] == "Tesla T4" and d["env"]["git"] == "ae8479f"
    assert d["env"]["git_dirty"] is False
    assert all(c["bitwise_equal"] for c in d["cells"])
    flat = _flat()
    base = 1118.9
    step = 32 / base * 1e3
    for rows in ("mixed", "idle"):
        c = cells[(32, rows)]
        per, fus = c["per_proj_ms"]["mean"], c["fused_ms"]["mean"]
        want = f"| {rows} | {per:.2f} ms | {fus:.2f} ms | {per - fus:.2f} ms |"
        assert want in flat, want
    mixed, idle = cells[(32, "mixed")], cells[(32, "idle")]
    assert f"{100 * idle['per_proj_ms']['mean'] / step:.1f}" == "3.8"
    saved = mixed["per_proj_ms"]["mean"] - mixed["fused_ms"]["mean"]
    assert f"{100 * saved / step:.2f}" == "0.56"
    assert "about 3.8% of a step" in flat and "about 0.56% of one" in flat
    assert f"{5.49 - 100 * saved / step:.1f}" == "4.9"
    assert f"{5.86 - 100 * saved / step:.1f}" == "5.3"
    assert "(point estimate 4.9%)" in flat and "(point estimate 5.3%)" in flat
    assert (
        f"fused mixed {mixed['fused_ms']['mean']:.2f} ms against fused idle "
        f"{idle['fused_ms']['mean']:.2f} ms" in flat
    )
    assert d["best"] == qs.QKV_CFG
    assert "block_k 512, block_n 256, one program for all of q, 4 warps" in flat
    assert "ten repeats" in flat and d["args"]["repeats"] == 10


def test_the_docs_clock_refusal_is_the_profile_sessions():
    clock = json.loads((PROFILE / "clock.result.json").read_text())
    assert clock["lock_rc"] != 0
    assert "does not have permission to change clocks" in clock["lock_out"]
    assert '"does not have permission to change clocks"' in _flat()
    setup = json.loads((PROFILE / "setup.result.json").read_text())
    assert setup["sha"].startswith("ae8479f") and setup["dirty"] == ""


# --- the script ---------------------------------------------------------------


def _consts() -> dict:
    spec = importlib.util.spec_from_file_location("kaggle_lora_qkv", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return vars(mod)


def test_the_study_parses_the_scripts_args_as_the_scorer_wants():
    k = _consts()
    a = ls.parse_args([*k["GRAPHS_ARGS"].split(), "--out", "/x/y.json"])
    assert {key: getattr(a, key) for key in qs.ARGS} == qs.ARGS
    assert k["GRAPHS_JSON"] == qs.STUDY_JSON
    assert ls.conditions(a.kernel_ab, a.swap_ab, a.fixed_ab) == qs.CONDITIONS
    assert len(qs.CONDITIONS) == RUNS  # every condition in every position once
    assert (a.max_tokens - 1) // a.swap_every == qs.SWAPS


def test_the_script_runs_the_docs_tests_and_configs():
    k = _consts()
    files = re.findall(r"tests/\S+\.py", k["TESTS"])
    assert files == [
        "tests/test_lora_qkv.py",
        "tests/test_lora_graphs.py",
        "tests/test_lora_study.py",
        "tests/test_lora_delta.py",
        "tests/test_lora.py",
        "tests/test_lora_async_copy.py",
    ]
    flat = _flat()
    for f in files:
        assert f"`{f}`" in flat
        assert (ROOT / f).exists()
    assert k["KERNEL_CFG"] == qs.KERNEL_CFG and k["QKV_CFG"] == qs.QKV_CFG
    assert json.loads(k["STUDY_ENV"]["NANOSERVE_LORA_QKV_CFG"]) == qs.QKV_CFG
    assert json.loads(k["STUDY_ENV"]["NANOSERVE_LORA_KERNEL_CFG"]) == qs.KERNEL_CFG
    assert k["SHA"] == "__SHA__"
    assert "NANOSERVE_LORA_QKV_CFG" in k["UNSET"]
    assert "swap" not in k["BUNDLE"] and "kdef" not in SCRIPT.read_text()


def test_the_clock_bounds_are_inclusive(tmp_path):
    hits = _hits(_score(tmp_path, mhz={"idle_ks": 1295.0 - 25.0}))
    assert hits["6"]
    hits = _hits(_score(tmp_path, mhz={"idle_ks": 1295.0 + 25.0}))
    assert hits["6"]
    # 30 MHz above mixed_k, with a gain that survives the division
    tp = _tps(gains={"mixed_kq": ("mixed_k", 3.0)})
    res = _score(tmp_path, tps=tp, mhz={"mixed_kq": 1185.0 + 30.0})
    assert res["items"]["6"]["hit"], res["items"]["6"]
    assert res["items"]["6"]["per_mhz_gain"] == pytest.approx(
        100 * (1.03 * 1185 / 1215 - 1)
    )
    # per MHz exactly at the bound counts
    f = 1185.0 * 1.006 / 1.00100000001
    assert _hits(_score(tmp_path, mhz={"mixed_kq": f}))["6"]


def test_a_run_with_no_gain_is_not_positive(tmp_path):
    hits = _hits(_score(tmp_path, tps=_tps(run_gains={"idle_ks": [4.0] * 13 + [0.0]})))
    assert not hits["2"]
    tp = _tps(run_gains={"mixed_kq": [1.0] * 9 + [0.0] * 5})
    assert not _hits(_score(tmp_path, tps=tp))["3"]


@pytest.mark.parametrize("arm", ["hotswap_kq", "hotswap_katq", "hotswap_k"])
def test_every_swapping_arm_must_make_its_swaps(tmp_path, arm):
    res = _score(tmp_path, loads={arm: 14})
    assert not res["items"]["1"]["checks"]["swaps"]


def test_a_row_cost_of_exactly_five_percent_misses(tmp_path):
    for c in ("mixed_kq", "hotswap_katq"):
        other = "hotswap_katq" if c == "mixed_kq" else "mixed_kq"
        res = _score(
            tmp_path,
            tps=_tps(costs={"mixed_k": 0.045, "hotswap_kat": 0.045}),
            conds={c: {"cost_vs_base": 0.05}, other: {"cost_vs_base": 0.049}},
        )
        assert res["items"]["1"]["hit"]
        assert res["row"]["row"] == "missed", c


# the prediction is frozen once pushed: its byte length at the push, and the
# pushed text must be a byte prefix of the doc
PREDICTION_BYTES = 11980
PUSHED = "1d95c7c823ba86ac0517cd82de989ab8c98c97a4"
RES = ROOT / "results" / "lora_qkv_t4"


def test_the_pushed_prediction_is_a_prefix():
    import subprocess

    pushed = subprocess.run(
        ["git", "show", f"{PUSHED}:docs/lora_qkv_t4.md"],
        capture_output=True,
        cwd=ROOT,
        check=True,
    )
    assert len(pushed.stdout) == PREDICTION_BYTES
    assert DOC.read_bytes()[:PREDICTION_BYTES] == pushed.stdout


def test_the_summary_is_the_scorer_on_the_session():
    setup = json.loads((RES / "session" / "setup.result.json").read_text())
    assert setup["sha"] == PUSHED and setup["dirty"] == ""
    got = json.loads(json.dumps(qs.summarize(str(RES / "session"), PUSHED[:12])))
    want = json.loads((RES / "summary.json").read_text())
    assert got == want


def _outcome() -> str:
    text = DOC.read_text()
    return " ".join(text[text.index("## 2026-12-18: the outcome") :].split())


def _study():
    return json.loads((RES / "session" / qs.STUDY_JSON).read_text())


def test_the_outcome_table_is_the_summary():
    s = json.loads((RES / "summary.json").read_text())
    it, c = s["items"], s["session"]["conditions"]
    out = _outcome()
    hits = re.findall(r"\| (\d) \| [^|]+ \| (yes|no) \|", out)
    assert hits == [(k, "yes" if v["hit"] else "no") for k, v in it.items()]
    assert "Six of seven items hit" in out and sum(v["hit"] for v in it.values()) == 6

    def pct(k):
        return f"{100 * c[k]['cost']:.2f}%"

    def pts(k):
        return f"{s['session']['gains'][k]['mean']:.2f} points"

    i6 = it["6"]
    for text in (
        f"idle_ks's cost {pct('idle_ks')}; its paired gain over idle_k {pts('idle_ks/idle_k')}, "
        f"positive in all {it['2']['positive_runs']} runs",
        f"mixed_kq's paired gain over mixed_k {pts('mixed_kq/mixed_k')}, positive in "
        f"{it['3']['positive_runs']} of 14 runs",
        f"mixed_kq's cost {pct('mixed_kq')}",
        f"hotswap_katq's paired gain over hotswap_kat {pts('hotswap_katq/hotswap_kat')}; "
        f"its cost {pct('hotswap_katq')}",
        f"idle_ks's timed clock {-i6['idle_ks_minus_base_mhz']:.1f} MHz below base's",
        f"mixed_kq's {-i6['mixed_kq_minus_mixed_k_mhz']:.1f} MHz below mixed_k's",
        f"mixed_kq's per-MHz gain {i6['per_mhz_gain']:.2f} points",
        f"missed: mixed_kq {pct('mixed_kq')} and hotswap_katq {pct('hotswap_katq')}",
        f"down from idle_k's {pct('idle_k')} in the same session",
        f"mixed_k cost {pct('mixed_k')} and hotswap_kat {pct('hotswap_kat')}",
        f"its gain per MHz ({i6['per_mhz_gain']:.2f} points)",
        f"hotswap_katq gained {s['session']['gains']['hotswap_katq/hotswap_kat']['mean']:.2f}",
    ):
        assert text in out, text
    assert s["row"]["row"] == "missed"


def test_the_outcomes_run_figures_are_the_session():
    d = _study()
    c = d["conditions"]
    out = _outcome()
    base = c["base"]["tok_s"]
    mean = sum(base) / len(base)
    assert f"{mean:,.1f}" == "1,081.5" and "14-run mean of 1,081.5" in out
    assert f"{base[0]:,.0f}" == "1,179" and f"{100 * (base[0] / mean - 1):.0f}" == "9"
    assert max(abs(x / mean - 1) for x in base[1:]) <= 0.011
    gap = [100 * (1 - a / b) for a, b in zip(c["idle_ks"]["tok_s"], base)]
    assert (f"{min(gap[1:]):.2f}", f"{max(gap[1:]):.2f}", f"{gap[0]:.2f}") == (
        "-0.41",
        "2.49",
        "4.41",
    )
    assert "gap to base is -0.41% to 2.49%" in out and "run 0 (4.41%)" in out

    def cost13(k):
        x = c[k]["tok_s"][1:]
        return f"{100 * (1 - sum(x) / sum(base[1:])):.2f}%"

    assert (
        f"mixed_kq costs {cost13('mixed_kq')} and hotswap_katq {cost13('hotswap_katq')}"
        in out
    )
    assert cost13("mixed_kq") == "5.10%" and cost13("hotswap_katq") == "5.31%"
    fg = [
        100 * (a / b - 1) for a, b in zip(c["mixed_kq"]["tok_s"], c["mixed_k"]["tok_s"])
    ]
    assert [i for i, x in enumerate(fg) if x <= 0] == [0, 1, 2]
    assert "(-2.25, -0.78 and -0.98 points)" in out
    assert [f"{x:.2f}" for x in fg[:3]] == ["-2.25", "-0.78", "-0.98"]
    assert (f"{min(fg[3:]):.2f}", f"{max(fg[3:]):.2f}") == ("0.26", "1.16")
    assert "Over runs 3 to 13 the gain is 0.26 to 1.16 points" in out


def test_the_outcomes_clocks_are_the_session():
    d = _study()
    by: dict = {}
    for g in d["env"]["row_gates"]:
        by.setdefault(g["cond"], {})[g["run"]] = g
    out = _outcome()
    diff = [
        by["idle_ks"][r]["gpu_timed"]["sm_mhz_mean"]
        - by["base"][r]["gpu_timed"]["sm_mhz_mean"]
        for r in range(RUNS)
    ]
    assert all(x < 0 for x in diff)
    assert (f"{-max(diff):.0f}", f"{-min(diff):.0f}") == ("8", "219")
    assert "(by 8 to 219 MHz, 58.6 on average)" in out
    s = json.loads((RES / "summary.json").read_text())
    w = s["session"]["timed_power_w"]
    assert (f"{w['idle_ks']:.1f}", f"{w['base']:.1f}") == ("67.5", "65.4")
    assert "at 67.5 W against base's 65.4 W" in out
    win = sum(by["base"][r]["gpu_during"]["sm_mhz_mean"] for r in range(RUNS)) / RUNS
    assert (
        f"{win:,.0f}" == "1,242"
        and f"{s['session']['timed_mhz']['base']:,.0f}" == "1,020"
    )
    assert "ran at 1,242 MHz. Over its timed part it ran at 1,020" in out
    n = {by[c][r]["gpu_timed"]["n"] for c in by for r in range(RUNS)}
    assert (min(n), max(n)) == (6, 9) and "6 to 9 samples at 0.5 s" in out
    assert all(
        by[c][r]["gpu_timed"]["throttle_share"] == 1.0 for c in by for r in range(RUNS)
    )
    prior = json.loads((ROOT / "results" / "lora_swap_t4" / "summary.json").read_text())
    assert f"{prior['clock']['base']['mhz']:,.0f}" == "1,295"


def test_the_outcomes_session_facts():
    out = _outcome()
    tests = json.loads((RES / "session" / "tests.result.json").read_text())
    assert tests["last"].startswith("156 passed") and "passed 156 CUDA tests" in out
    log = json.loads((RES / "session" / "kernel.log").read_text())
    hours = (log[-1]["time"] - log[0]["time"]) / 3600
    assert f"{hours:.2f}" == "0.35" and "used 0.35 GPU-hours" in out
    assert "Kaggle version 1 at 1d95c7c" in out and PUSHED.startswith("1d95c7c")
