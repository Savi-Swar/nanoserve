"""bench/lora_int8_t4_summary.py on hand-made sessions, the prediction doc
(docs/lora_int8_t4.md) against the scorer's bands, and the Kaggle script
(scripts/kaggle_lora_int8.py), read without running it."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re

import pytest

from bench import lora_int8_t4_summary as qs
from bench import lora_study as ls
from tests.test_readme_numbers import directed

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "kaggle_lora_int8.py"
SHA = "c" * 40
RUNS = qs.ARGS["runs"]
BASE = 1100.0


def mid(band):
    return (band[0] + band[1]) / 2


def _tps(costs=None, gains=None, run_gains=None):
    """Per-run tok/s: base flat, fp16 arms at their cost, each int8 arm its
    gain over its fp16 arm (the band's midpoint unless given), run by run
    when run_gains names it."""
    costs = {
        "base": 0.0,
        "mixed_k": 0.055,
        "hotswap_kat": 0.059,
        "idle_ks": 0.004,
        **(costs or {}),
    }
    out = {c: [BASE * (1 - k)] * RUNS for c, k in costs.items()}
    g = {
        "mixed_k8": ("mixed_k", mid(qs.MIXED_GAIN)),
        "hotswap_kat8": ("hotswap_kat", mid(qs.SWAP_GAIN)),
    }
    for x, (y, v) in g.items():
        v = (gains or {}).get(x, v)
        per = (run_gains or {}).get(x, [v] * RUNS)
        out[x] = [b * (1 + p / 100) for b, p in zip(out[y], per)]
    return out


def _predicted_tps():
    """tok/s with each int8 arm's cost at its band's midpoint."""
    k8, kat8 = mid(qs.MIXED_K8), mid(qs.KAT8)
    gm = mid(qs.MIXED_GAIN)
    gh = mid(qs.SWAP_GAIN)
    # fp16 costs consistent with the gains: (1 - c8) = (1 - c) (1 + g)
    return _tps(
        costs={
            "mixed_k": 1 - (1 - k8) / (1 + gm / 100),
            "hotswap_kat": 1 - (1 - kat8) / (1 + gh / 100),
        }
    )


QUALITY = {
    "top1_int8": max(qs.TOP1, 0.0) + (1 - max(qs.TOP1, 0.0)) / 2,
    "min_top1_int8": max(qs.TOP1_MIN, 0.0) + (1 - max(qs.TOP1_MIN, 0.0)) / 2,
    "top1_adapter": 0.6,
    "kl_adapter": 0.5,
    "max_logit_diff": 0.05,
}
QUALITY["kl_int8"] = qs.KL_SHARE * QUALITY["kl_adapter"] / 2


def _session(
    tmp_path,
    *,
    tps=None,
    conds=None,
    loads=15,
    args=None,
    stable=None,
    quality=None,
    quality_args=None,
    adapters=50,
    identical=None,
    drop=(),
    rc=0,
    qrc=0,
    mhz=1200.0,
    setup=None,
):
    d = tmp_path / "out"
    d.mkdir(parents=True, exist_ok=True)
    tps = tps or _predicted_tps()
    base = sum(tps["base"]) / RUNS
    rows = {}
    for c, xs in tps.items():
        n = 28 * 4 * 3  # captured launches, any positive count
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
                "kernel": 0 if c in ("base", "idle_ks") else n,
                "reference": 0,
                "qkv": 0,
                "qkv_reference": 0,
                "int8": n if c in qs.INT8_ARMS else 0,
            },
        }
        rows[c].update((conds or {}).get(c, {}))
    gates = []
    for r in range(RUNS):
        for c in ls.rotation(qs.CONDITIONS, r):
            gates.append(
                {
                    "run": r,
                    "cond": c,
                    "gpu_timed": None
                    if mhz is None
                    else {"sm_mhz_mean": mhz, "power_w_mean": 68.0},
                    "swap_host": {
                        "load_s": 0.04 if c in qs.SWAPPING else 0.0,
                        "loads": loads if c in qs.SWAPPING else 0,
                        "apply_s": 0.01,
                        "applies": 127,
                    },
                }
            )
    ident = qs.IDENTICAL if identical is None else identical
    study = {
        "valid": True,
        "invalid_reason": None,
        "args": {**qs.ARGS, **(args or {})},
        "env": {
            "git": SHA[:12],
            "git_dirty": False,
            "graphs_captured": True,
            "lora_kernel_cfg": dict(qs.KERNEL_CFG),
            "slot_bytes": {"fp": 9_000_000, "int8": 4_600_000},
            "row_gates": gates,
        },
        "swaps_per_run": 15,
        "tokens_stable": {c: True for c in qs.CONDITIONS} | (stable or {}),
        "int8_vs_fp16": {
            "mixed_k8": {"rows": 32, "identical": ident, "first_diff": [128] * 32},
            "hotswap_kat8": {"rows": 32, "identical": 20, "first_diff": [128] * 32},
        },
        "conditions": rows,
    }
    q = {
        "args": {**qs.QUALITY_ARGS, **(quality_args or {})},
        "pooled": {**QUALITY, **(quality or {})},
        "adapters": [{"adapter": f"a{k}"} for k in range(adapters)],
    }
    files = {
        "setup.result.json": {
            "sha": SHA,
            "dirty": "",
            **{k: 0 for k in qs.SETUP_RCS},
            **(setup or {}),
        },
        "tests.result.json": {"rc": 0, "ok": True, "last": "200 passed"},
        "graphs.result.json": {"rc": rc},
        "quality.result.json": {"rc": qrc},
        qs.STUDY_JSON: study,
        qs.QUALITY_JSON: q,
    }
    for name, obj in files.items():
        if name not in drop:
            (d / name).write_text(json.dumps(obj))
    return str(d)


def _score(tmp_path, **kw):
    return qs.summarize(_session(tmp_path, **kw), SHA[:12])


def test_the_bands_are_set():
    """The prediction's bands are filled in (not the scorer's placeholders)."""
    for band in (qs.MIXED_GAIN, qs.SWAP_GAIN, qs.MIXED_K8, qs.KAT8):
        assert band[0] < band[1]
    assert 0 < qs.TOP1_MIN <= qs.TOP1 < 1 and 0 < qs.KL_SHARE < 1
    assert 0 < qs.IDENTICAL <= 32


def test_a_session_as_predicted_hits_every_item(tmp_path):
    res = _score(tmp_path)
    assert {k: v["hit"] for k, v in res["items"].items()} == {
        str(i): True for i in range(1, 9)
    }, res["items"]
    assert res["row"]["row"] == qs.PREDICTED_ROW
    assert all(res["items"]["1"]["checks"].values())


def test_each_order_holds_half_the_runs():
    for x, y in qs.PAIRS.values():
        first = qs.first_in_order(x, y, RUNS)
        assert sum(first) == RUNS // 2 == 9


@pytest.mark.parametrize(
    "pair,arm", [("mixed", "mixed_k8"), ("hotswap", "hotswap_kat8")]
)
def test_a_gain_that_holds_in_one_order_only_misses(tmp_path, pair, arm):
    x, y = qs.PAIRS[pair]
    band = qs.MIXED_GAIN if pair == "mixed" else qs.SWAP_GAIN
    first = qs.first_in_order(x, y, RUNS)
    # the mean stays in the band, but the second order sits below it
    lo, hi = band[1], band[0] - (band[1] - band[0]) * 0.5
    per = [lo if f else hi for f in first]
    res = _score(tmp_path, tps=_tps(run_gains={arm: per}))
    item = res["items"]["2" if pair == "mixed" else "3"]
    assert not item["hit"]
    assert item["first"] == pytest.approx(lo) and item["second"] == pytest.approx(hi)
    assert item["n_first"] == 9


@pytest.mark.parametrize(
    "kw,check",
    [
        ({"setup": {"sha": "d" * 40}}, "sha"),
        ({"setup": {"dirty": " M x"}}, "clean"),
        ({"setup": {"rc_sync": 1}}, "setup_rc"),
        ({"rc": 1}, "rc"),
        ({"drop": (qs.STUDY_JSON,)}, "file"),
        ({"args": {"runs": 17}}, "as_written"),
        ({"args": {"only": None}}, "as_written"),
        (
            {
                "conds": {
                    "mixed_k8": {
                        "delta_launches": {"kernel": 9, "reference": 0, "int8": 0}
                    }
                }
            },
            "int8_kernel",
        ),
        (
            {
                "conds": {
                    "mixed_k8": {
                        "delta_launches": {"kernel": 9, "reference": 0, "int8": 8}
                    }
                }
            },
            "int8_kernel",
        ),
        (
            {
                "conds": {
                    "mixed_k8": {
                        "delta_launches": {"kernel": 9, "reference": 1, "int8": 9}
                    }
                }
            },
            "int8_kernel",
        ),
        (
            {
                "conds": {
                    "mixed_k": {
                        "delta_launches": {"kernel": 9, "reference": 0, "int8": 1}
                    }
                }
            },
            "int8_kernel",
        ),
        ({"loads": 14}, "swaps"),
        ({"stable": {"hotswap_kat8": False}}, "tokens_stable"),
        ({"mhz": None}, "clock"),
        ({"qrc": 1}, "quality"),
        ({"drop": (qs.QUALITY_JSON,)}, "quality"),
        ({"adapters": 49}, "quality"),
        ({"quality_args": {"std": 0.3}}, "quality"),
    ],
)
def test_each_check_of_item_1_fails_alone(tmp_path, kw, check):
    res = _score(tmp_path, **kw)
    checks = res["items"]["1"]["checks"]
    assert not checks[check], checks
    assert not res["items"]["1"]["hit"]
    assert res["row"]["row"] == "not called"


def test_the_row_is_missed_at_five_percent_and_when_quality_fails(tmp_path):
    k8 = mid(qs.MIXED_K8)
    t = _tps(costs={"hotswap_kat": 1 - 0.95 / (1 + mid(qs.SWAP_GAIN) / 100)})
    t["mixed_k8"] = [BASE * (1 - k8)] * RUNS
    res = _score(tmp_path, tps=t)
    assert res["row"]["hotswap_kat8"] == pytest.approx(0.05)
    assert res["row"]["row"] == "missed"
    res = _score(tmp_path / "q", quality={"top1_int8": qs.TOP1 - 1e-6})
    assert not res["items"]["6"]["hit"] and res["row"]["row"] == "missed"


def test_quality_band_edges_are_inclusive(tmp_path):
    edge = {
        "top1_int8": qs.TOP1,
        "min_top1_int8": qs.TOP1_MIN,
        "kl_int8": qs.KL_SHARE * QUALITY["kl_adapter"],
    }
    assert _score(tmp_path, quality=edge)["items"]["6"]["hit"]
    over = {**edge, "kl_int8": qs.KL_SHARE * QUALITY["kl_adapter"] * 1.001}
    assert not _score(tmp_path / "a", quality=over)["items"]["6"]["hit"]
    low = {**edge, "min_top1_int8": qs.TOP1_MIN - 1e-6}
    assert not _score(tmp_path / "b", quality=low)["items"]["6"]["hit"]


def test_identical_rows_at_least(tmp_path):
    assert _score(tmp_path, identical=qs.IDENTICAL)["items"]["7"]["hit"]
    res = _score(tmp_path / "a", identical=qs.IDENTICAL - 1)
    assert (
        not res["items"]["7"]["hit"]
        and res["items"]["7"]["identical"] == qs.IDENTICAL - 1
    )


def test_cost_bands(tmp_path):
    for arm, band, item in (
        ("mixed_k8", qs.MIXED_K8, "4"),
        ("hotswap_kat8", qs.KAT8, "5"),
    ):
        for cost, hit in (
            (band[0] + 1e-9, True),
            (band[1] - 1e-9, True),
            (band[1] + 0.002, False),
        ):
            t = _predicted_tps()
            t[arm] = [BASE * (1 - cost)] * RUNS
            res = _score(tmp_path / f"{arm}{cost}", tps=t)
            assert res["items"][item]["hit"] == hit, (arm, cost)
            assert res["items"][item][arm] == pytest.approx(cost)


def test_a_missing_session_is_not_called_and_does_not_raise(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    res = qs.summarize(str(d), SHA[:12])
    assert res["row"]["row"] == "not called"
    assert not any(v["hit"] for k, v in res["items"].items() if k != "8")


# --- the Kaggle script, read ------------------------------------------------


def _script():
    spec = importlib.util.spec_from_file_location("kaggle_lora_int8", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_script_runs_the_study_as_the_scorer_expects():
    m = _script()
    a = ls.parse_args(m.GRAPHS_ARGS.split())
    for k, v in qs.ARGS.items():
        assert getattr(a, k) == v, k
    assert m.GRAPHS_JSON == qs.STUDY_JSON and m.QUALITY_JSON == qs.QUALITY_JSON
    assert m.KERNEL_CFG == qs.KERNEL_CFG
    assert json.loads(m.STUDY_ENV["NANOSERVE_LORA_KERNEL_CFG"]) == qs.KERNEL_CFG
    q = m.QUALITY_ARGS.split()
    assert q[q.index("--model") + 1] == qs.QUALITY_ARGS["model"]
    for t in ("test_lora_int8.py", "test_lora_int8_study.py", "test_lora_graphs.py"):
        assert t in m.TESTS
    assert m.SHA == "__SHA__"


def test_the_quality_run_defaults_are_the_scored_ones(monkeypatch, tmp_path):
    """The script passes only device, model and label: quality_main's
    defaults are what item 1 checks the file's args against."""
    import server.model
    from tests.tiny import tiny_runner

    seen = {}

    def quality(runner, a):
        seen.update(vars(a))
        return {"pooled": {}, "adapters": []}

    monkeypatch.setattr(ls, "quality", quality)
    m = tiny_runner()
    monkeypatch.setattr(server.model, "ModelRunner", lambda *a, **k: m)
    monkeypatch.setattr(ls, "print", lambda *a, **k: None, raising=False)
    k = _script()
    argv = k.QUALITY_ARGS.split() + ["--out", str(tmp_path / "q.json")]
    with pytest.raises(KeyError):  # the stand-in result has no pooled figures
        ls.quality_main(argv)
    assert {k: seen[k] for k in qs.QUALITY_ARGS} == qs.QUALITY_ARGS


# --- the doc ------------------------------------------------------------------

DOC = ROOT / "docs" / "lora_int8_t4.md"
PROFILE = ROOT / "results" / "lora_int8_profile_t4" / "session_v2"
PRIOR = ROOT / "results" / "lora_qkv_t4" / "session" / "lora_study_t4_qkv.json"


def _prediction() -> str:
    text = DOC.read_text()
    i = text.find("\n## 20")  # the first dated addendum, once there is one
    return text if i < 0 else text[:i]


def _flat() -> str:
    return " ".join(_prediction().split())


def test_the_docs_table_has_the_scorers_items():
    items = re.findall(r"^\| (\d+) +\|", _prediction(), re.M)
    assert items == [str(i) for i in range(1, 9)]


def _pct(x) -> str:
    return f"{100 * x:.1f}%"


def test_the_doc_states_the_scorers_bands():
    flat = re.sub(r" +\|", " |", _flat())
    for text in (
        f"mixed_k8's paired gain over mixed_k is {qs.MIXED_GAIN[0]} to "
        f"{qs.MIXED_GAIN[1]} points, in the mean and in each order",
        f"hotswap_kat8's paired gain over hotswap_kat is {qs.SWAP_GAIN[0]} to "
        f"{qs.SWAP_GAIN[1]} points, in the mean and in each order",
        f"mixed_k8's cost: {_pct(qs.MIXED_K8[0])} to {_pct(qs.MIXED_K8[1])} "
        "(point estimate 4.4%)",
        f"hotswap_kat8's cost: {_pct(qs.KAT8[0])} to {_pct(qs.KAT8[1])} "
        "(point estimate 4.9%)",
        f"at least {qs.TOP1} pooled and at least {qs.TOP1_MIN} for every adapter",
        f"at most {_pct(qs.KL_SHARE)} of the adapter's own KL",
        f"at least {qs.IDENTICAL} of mixed_k8's 32 rows decode the same 128 tokens",
        f"| 8 | the row: {qs.PREDICTED_ROW} |",
        "the mixed_k8 and hotswap_kat8 costs are both under 5.0%",
        "--batch 32 --runs 18`",
        "block_k 256, block_n 256, n_split 0, num_warps 16",
    ):
        assert text in flat, text
    assert qs.TARGET == 0.05 and qs.ARGS["runs"] == RUNS == 18
    assert qs.ARGS["only"] == "mixed_k,hotswap_kat,idle_ks,mixed_k8,hotswap_kat8"
    assert qs.ARGS["only"] in flat


def test_the_docs_prior_costs_are_the_last_session():
    c = json.loads(PRIOR.read_text())["conditions"]
    flat = re.sub(r" +\|", " |", _flat())
    base = c["base"]["mean"]
    assert f"{base:,.1f}" == "1,081.5" and "the plain model's 1,081.5 tokens/s" in flat
    for k, want in (("mixed_k", "5.67%"), ("hotswap_kat", "6.18%")):
        assert f"{100 * c[k]['cost_vs_base']:.2f}%" == want
        assert re.search(rf"\| {k} \([^)]*\) \| {re.escape(want)} \|", flat), k
    steps = {k: 32 / c[k]["mean"] * 1e3 for k in ("base", "mixed_k", "hotswap_kat")}
    assert f"{steps['base']:.2f}" == "29.59" and "about 29.59 ms" in flat
    assert "mixed_k's is 31.37 ms and hotswap_kat's 31.54 ms" in flat
    assert (f"{steps['mixed_k']:.2f}", f"{steps['hotswap_kat']:.2f}") == (
        "31.37",
        "31.54",
    )


def _cells():
    d = json.loads((PROFILE / "lora_int8_profile_t4.json").read_text())
    return d, {(c["M"], c["rows"]): c for c in d["cells"]}


def test_the_docs_profile_figures_are_the_committed_session():
    d, cells = _cells()
    assert d["env"]["gpu"] == "Tesla T4" and d["env"]["git"] == "72c4b627"
    assert d["env"]["git_dirty"] is False and d["args"]["repeats"] == 10
    setup = json.loads((PROFILE / "setup.result.json").read_text())
    assert setup["sha"].startswith("72c4b62") and setup["dirty"] == ""
    tests = json.loads((PROFILE / "tests.result.json").read_text())
    assert tests["ok"] and tests["last"].startswith("217 passed")
    assert "passed 217 CUDA tests" in _flat()
    flat = re.sub(r" +\|", " |", _flat())
    arms = ("fp16", "fp16_best", "int8", "int8_best")
    for rows in ("mixed", "idle"):
        ms = [cells[(32, rows)][f"{k}_ms"]["mean"] for k in arms]
        want = f"| {rows} | " + " | ".join(f"{x:.3f} ms" for x in ms) + " |"
        assert want in flat, want
    # the search: every config ran, both banks at the same best
    assert all(t["ms"] is not None for v in d["tried"].values() for t in v)
    assert {k: len(v) for k, v in d["tried"].items()} == {"fp16": 36, "int8": 36}
    assert d["best"] == {"fp16": qs.KERNEL_CFG, "int8": qs.KERNEL_CFG}
    m, i = cells[(32, "mixed")], cells[(32, "idle")]
    r = m["int8_best_over_fp16_best"]
    assert (f"{r['median']:.3f}", f"{r['min']:.3f}", f"{r['max']:.3f}") == (
        "0.745",
        "0.741",
        "0.755",
    )
    assert "0.745x of fp16 tuned (0.741 to 0.755 over the ten repeats)" in flat
    fb, ib = m["fp16_best_ms"]["mean"], m["int8_best_ms"]["mean"]
    tune = m["fp16_ms"]["mean"] - fb
    assert f"{fb - ib:.3f}" == "0.358" and f"{tune:.3f}" == "0.075"
    assert "0.358 ms less per step" in flat and "saves 0.075 ms" in flat
    assert f"{i['int8_best_over_fp16_best']['median']:.3f}" == "1.028"
    assert "int8 is slower (1.028x)" in flat
    b = m["bytes_per_step"]
    assert (f"{b['int8'] / 1e6:.1f}", f"{b['fp16'] / 1e6:.1f}") == ("139.9", "278.9")
    assert "reads 139.9 MB instead of 278.9 MB" in flat


def test_the_docs_derived_costs_follow_from_the_two_files():
    c = json.loads(PRIOR.read_text())["conditions"]
    _, cells = _cells()
    m = cells[(32, "mixed")]
    tune = m["fp16_ms"]["mean"] - m["fp16_best_ms"]["mean"]
    add = m["fp16_best_ms"]["mean"] - m["int8_best_ms"]["mean"]
    base = 32 / c["base"]["mean"] * 1e3
    flat = _flat()
    got = {}
    for k in ("mixed_k", "hotswap_kat"):
        s16 = 32 / c[k]["mean"] * 1e3 - tune
        s8 = s16 - add
        got[k] = (
            f"{100 * (1 - base / s16):.2f}%",
            f"{100 * (1 - base / s8):.2f}%",
            f"{100 * (s16 / s8 - 1):.2f}",
        )
    assert got == {
        "mixed_k": ("5.45%", "4.35%", "1.16"),
        "hotswap_kat": ("5.95%", "4.87%", "1.15"),
    }
    for text in (
        "mixed_k at the tuned config 5.45% and mixed_k8 4.35% (point estimate 4.4%), "
        "a paired gain of 1.16 points",
        "hotswap_kat at the tuned config 5.95% and hotswap_kat8 4.87% (point "
        "estimate 4.9%), a gain of 1.15 points",
    ):
        assert text in flat, text
    # the point estimates sit inside their bands, under the target
    assert qs.MIXED_K8[0] < 0.0435 < qs.MIXED_K8[1] and 0.0435 < qs.TARGET
    assert qs.KAT8[0] < 0.0487 < qs.KAT8[1] and 0.0487 < qs.TARGET
    assert qs.MIXED_GAIN[0] < 1.16 < qs.MIXED_GAIN[1]
    assert qs.SWAP_GAIN[0] < 1.15 < qs.SWAP_GAIN[1]


def test_the_docs_quality_figures_are_the_committed_session():
    q = json.loads((PROFILE / qs.QUALITY_JSON).read_text())
    assert q["args"] == {**q["args"], **qs.QUALITY_ARGS}
    p = q["pooled"]
    assert (f"{p['top1_int8']:.3f}", f"{p['min_top1_int8']:.3f}") == ("0.999", "0.984")
    assert (f"{p['kl_int8']:.1e}", f"{p['kl_adapter']:.3f}") == ("2.5e-05", "0.070")
    assert f"{100 * p['kl_int8'] / p['kl_adapter']:.2f}%" == "0.04%"
    flat = _flat()
    for text in (
        "agreed with fp16's at 0.999 pooled, at least 0.984 for every adapter",
        "Its KL from fp16 was 2.5e-05, against 0.070",
        "about 0.04% as much as the adapter does",
    ):
        assert text in flat, text
    # the profile's quality passes item 6's bands with room
    assert p["top1_int8"] >= qs.TOP1 and p["min_top1_int8"] >= qs.TOP1_MIN
    assert p["kl_int8"] <= qs.KL_SHARE * p["kl_adapter"] / 4
    sb = p["slot_bytes"]
    assert (f"{sb['int8'] / 1e6:.2f}", f"{sb['fp'] / 1e6:.2f}") == ("4.37", "8.72")
    assert "a slot is 4.37 MB instead of 8.72 MB" in flat


def test_the_v1_quality_failure_is_the_committed_one():
    v1 = PROFILE.parent / "session_v1"
    q = json.loads((v1 / "quality.result.json").read_text())
    assert q["rc"] == 1 and "KeyError: 'a0'" in (v1 / "quality.log").read_text()
    assert "(KeyError 'a0')" in _flat()


def test_the_docs_session_is_the_scripts():
    m = _script()
    session = _prediction().split("## The session")[1].split("## The prediction")[0]
    listed = re.findall(r"`(tests/test_[a-z0-9_]+\.py)`", session)
    assert listed == re.findall(r"tests/test_[a-z0-9_]+\.py", m.TESTS)
    flat = " ".join(session.split())
    flags = [t for t in m.GRAPHS_ARGS.split() if t.startswith("--")]
    for f in flags:
        assert f in ("--label", "--model") or f in flat, f
    assert f"with `{qs.ARGS['model']}`" in flat
    assert "--batch 32 --runs 18" in flat and qs.ARGS["only"] in flat
    caps = [m.CAPS_S[k] // 60 for k in ("tests", "graphs", "quality")]
    assert caps == [12, 50, 10]
    assert (
        "the parts' caps (12 + 50 + 10 minutes) and setup bound it at about 1.3" in flat
    )


# --- the outcome --------------------------------------------------------------

# the prediction is frozen once pushed: its byte length at the push, and the
# pushed text must be a byte prefix of the doc
PREDICTION_BYTES = 13634
PUSHED = "e475cb615dcba303ffe080c4b71d9b97499660e0"
RES = ROOT / "results" / "lora_int8_t4"


def test_the_pushed_prediction_is_a_prefix():
    import subprocess

    pushed = subprocess.run(
        ["git", "show", f"{PUSHED}:docs/lora_int8_t4.md"],
        capture_output=True,
        cwd=ROOT,
        check=True,
    )
    assert len(pushed.stdout) == PREDICTION_BYTES
    assert DOC.read_bytes()[:PREDICTION_BYTES] == pushed.stdout
    # the outcome starts right after the pushed text (its blank line first)
    assert DOC.read_bytes().index(b"\n## 2026-12-22: the outcome") == PREDICTION_BYTES


def test_the_summary_is_the_scorer_on_the_session():
    setup = json.loads((RES / "session" / "setup.result.json").read_text())
    assert setup["sha"] == PUSHED and setup["dirty"] == ""
    got = json.loads(json.dumps(qs.summarize(str(RES / "session"), PUSHED[:12])))
    want = json.loads((RES / "summary.json").read_text())
    assert got == want


def _outcome() -> str:
    text = DOC.read_text()
    return " ".join(text[text.index("## 2026-12-22: the outcome") :].split())


def _summary():
    return json.loads((RES / "summary.json").read_text())


# the bands pushed first, in the scorer at 39a5f50 (19:08:25Z, before any GPU
# run for this row), as written here and as read from git below
REGISTERED_AS_WRITTEN = {
    "KERNEL_WARPS": 4,
    "MIXED_GAIN": (1.0, 3.5),
    "SWAP_GAIN": (0.8, 3.8),
    "MIXED_K8": (0.020, 0.045),
    "KAT8": (0.023, 0.049),
    "TOP1": 0.99,
    "TOP1_MIN": 0.97,
    "KL_SHARE": 0.01,
    "IDENTICAL": 24,
}


REGISTERED_NAMES = (
    "MIXED_GAIN", "SWAP_GAIN", "MIXED_K8", "KAT8", "TOP1", "TOP1_MIN", "KL_SHARE",
    "IDENTICAL", "TARGET",
)  # fmt: skip


def _constants_at(rev: str) -> dict:
    """The scorer's band constants at rev, parsed (git show + ast)."""
    import ast
    import subprocess

    src = subprocess.run(
        ["git", "show", f"{rev}:bench/lora_int8_t4_summary.py"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in REGISTERED_NAMES or name == "KERNEL_CFG":
                out[name] = ast.literal_eval(node.value)
    out["KERNEL_WARPS"] = out.pop("KERNEL_CFG")["num_warps"]
    return out


REGISTERED = _constants_at("39a5f50")


def test_the_registered_bands_are_39a5f50s():
    assert {k: REGISTERED[k] for k in REGISTERED_AS_WRITTEN} == REGISTERED_AS_WRITTEN
    moved = _constants_at("e475cb6")
    same = sorted(k for k in REGISTERED if REGISTERED[k] == moved[k])
    assert same == ["TARGET", "TOP1_MIN"]
    assert (REGISTERED["TOP1_MIN"], REGISTERED["TARGET"]) == (0.97, 0.05)


def test_the_registered_summary_scores_the_same_session():
    r, s = _registered(), _summary()
    assert r["session"] == s["session"]
    d = RES / "session"
    files = {
        "setup": json.loads((d / "setup.result.json").read_text()),
        "tests": json.loads((d / "tests.result.json").read_text()),
        "env": json.loads((d / "lora_study_t4_int8.json").read_text())["env"],
    }
    for name, f in files.items():
        kept = r["session"][name]
        assert kept and {k: f[k] for k in kept} == kept, name
    assert r["session"]["env"]["lora_kernel_cfg"]["num_warps"] == 16


def _registered():
    return json.loads((RES / "summary_registered_39a5f50.json").read_text())


def test_the_outcome_table_has_both_scores():
    s, r = _summary(), _registered()
    raw = DOC.read_text()
    out = re.sub(r" +\|", " |", raw[raw.index("## 2026-12-22: the outcome") :])
    rows = re.findall(
        r"^\| (\d) \|(?:[^|\n]+\|){3} (yes|no) \| (yes|no) \|$", out, re.M
    )
    assert rows == [
        (k, "yes" if r["items"][k]["hit"] else "no", "yes" if v["hit"] else "no")
        for k, v in s["items"].items()
    ]
    assert sum(v["hit"] for v in r["items"].values()) == 2
    assert sum(v["hit"] for v in s["items"].values()) == 5
    assert (r["row"]["row"], s["row"]["row"]) == ("not called", "missed")
    flat = " ".join(_outcome().split())
    for text in (
        "It is scored twice, and the row is not met under either.",
        "**Primary score: the bands registered first.**",
        "hits 2 of 8 items and does not call the row: its item 1 requires the "
        "registered 4-warp config, and the session ran 16 warps",
        "With only that config check set aside, its bands give 3 of 8 (items 1, 6 and 7).",
        "**Secondary score: bands moved after profile v2.**",
        "give 5 of 8 and call the row **missed**, against a prediction of met",
        "| 8 | the row: met | the row: met | not called; missed | no | no |",
    ):
        assert text in flat, text


def test_the_primary_score_is_the_registered_bands():
    s, r = _summary(), _registered()
    it = s["items"]
    m = s["row"]
    reg = {
        "2": all(
            REGISTERED["MIXED_GAIN"][0] <= it["2"][k] <= REGISTERED["MIXED_GAIN"][1]
            for k in ("mean", "first", "second")
        ),
        "3": all(
            REGISTERED["SWAP_GAIN"][0] <= it["3"][k] <= REGISTERED["SWAP_GAIN"][1]
            for k in ("mean", "first", "second")
        ),
        "4": REGISTERED["MIXED_K8"][0] <= m["mixed_k8"] <= REGISTERED["MIXED_K8"][1],
        "5": REGISTERED["KAT8"][0] <= m["hotswap_kat8"] <= REGISTERED["KAT8"][1],
        "6": it["6"]["top1_int8"] >= REGISTERED["TOP1"]
        and it["6"]["min_top1_int8"] >= REGISTERED["TOP1_MIN"]
        and it["6"]["kl_int8"] <= REGISTERED["KL_SHARE"] * it["6"]["kl_adapter"],
        "7": it["7"]["identical"] >= REGISTERED["IDENTICAL"],
    }
    assert reg == {k: r["items"][k]["hit"] for k in reg}
    assert reg == {"2": False, "3": False, "4": False, "5": False, "6": True, "7": True}
    checks = r["items"]["1"]["checks"]
    assert [k for k, ok in checks.items() if not ok] == ["as_written"]
    ran = s["session"]["env"]["lora_kernel_cfg"]["num_warps"]
    assert (REGISTERED["KERNEL_WARPS"], ran) == (4, 16)
    # with the config check set aside: items 1, 6, 7
    assert 1 + sum(reg.values()) == 3
    assert r["row"]["row"] == "not called" and not r["items"]["8"]["hit"]
    assert (
        r["row"]["mixed_k8"] == m["mixed_k8"]
        and r["row"]["hotswap_kat8"] == m["hotswap_kat8"]
    )


def _p(x, n=2):
    return f"{x:.{n}f}"


def test_the_outcome_figures_are_the_summary():
    s = _summary()
    it, ss = s["items"], s["session"]
    c = ss["conditions"]
    out = _outcome()
    g2, g3 = it["2"], it["3"]
    assert (_p(g2["mean"]), _p(g2["first"]), _p(g2["second"])) == (
        "0.05",
        "0.29",
        "-0.18",
    )
    assert (_p(g3["mean"]), _p(g3["first"]), _p(g3["second"])) == (
        "0.25",
        "0.43",
        "0.06",
    )
    assert "0.05 points; 0.29 with int8 first, -0.18 with fp16 first" in out
    assert "0.25 points; 0.43 with int8 first, 0.06 with fp16 first" in out
    assert (
        "the paired gains were 0.05 points with every row on its own adapter and 0.25"
        in out
    )
    cost = {k: f"{100 * c[k]['cost']:.2f}%" for k in c}
    assert (cost["mixed_k8"], cost["hotswap_kat8"]) == ("5.11%", "5.51%")
    assert (cost["mixed_k"], cost["hotswap_kat"]) == ("5.14%", "5.73%")
    assert "the costs, 5.11% and 5.51%" in out
    assert "fp16 cost 5.14% with every row on its own adapter and 5.73%" in out
    assert cost["idle_ks"] == "0.19%" and "The all-base skip cost 0.19%" in out
    assert f"{c['base']['mean']:,.1f}" == "1,033.7" and "1,033.7 tokens/s" in out
    q = ss["quality"]
    assert (f"{q['top1_int8']:.3f}", f"{q['min_top1_int8']:.3f}") == ("0.999", "0.984")
    assert f"{100 * q['kl_int8'] / q['kl_adapter']:.2f}%" == "0.04%"
    assert "0.999 pooled, 0.984 at least; 0.04%" in out
    assert it["7"]["identical"] == 24 and "| 24 |" in re.sub(r" +\|", " |", out)
    assert "24 of 32 rows decoded the same 128 tokens" in out


def test_the_outcome_spreads_and_clocks_are_the_session():
    d = json.loads((RES / "session" / qs.STUDY_JSON).read_text())
    c = d["conditions"]
    out = _outcome()
    spreads = []
    for x, y in (("mixed_k8", "mixed_k"), ("hotswap_kat8", "hotswap_kat")):
        g = [100 * (a / b - 1) for a, b in zip(c[x]["tok_s"], c[y]["tok_s"])]
        spreads.append((_p(min(g)), _p(max(g))))
    assert spreads == [("-2.52", "1.39"), ("-2.92", "2.56")]
    assert "from -2.52 to 1.39 points and from -2.92 to 2.56" in out
    assert min(d["int8_vs_fp16"]["mixed_k8"]["first_diff"]) == 14
    assert "the earliest difference at token 14" in out
    u = _summary()["unscored"]
    mhz = [v["timed_mhz"] for v in u["clock"].values()]
    lora = [
        u["clock"][k]["timed_mhz"]
        for k in ("base",) + qs.INT8_ARMS + ("mixed_k", "hotswap_kat")
    ]
    assert (
        f"{u['clock']['base']['timed_mhz']:.0f}" == "906"
        and "906 MHz timed clock" in out
    )
    assert (f"{min(lora):.0f}", f"{max(lora):.0f}") == ("906", "914")
    assert max(mhz) > 914  # idle_ks, the all-base skip, ran faster; not "every"
    w = [
        u["clock"][k]["timed_power_w"]
        for k in ("base",) + qs.INT8_ARMS + ("mixed_k", "hotswap_kat")
    ]
    assert (f"{min(w):.0f}", f"{max(w):.0f}") == ("65", "66")
    assert "drawing 65 to 66 W of the card's 70 W" in out
    h = u["host"]
    assert (
        f"{h['hotswap_kat8']['load_ms']:.0f}",
        f"{h['hotswap_kat']['load_ms']:.0f}",
    ) == (
        "296",
        "113",
    )
    assert "spent 296 ms on the load thread for its 15 loads, against 113 ms" in out


def test_the_outcome_and_readme_state_both_departures():
    out = _outcome()
    first = json.loads((RES / "summary_registered_39a5f50.json").read_text())
    hits = [k for k, v in first["items"].items() if v["hit"]]
    one = first["items"]["1"]["checks"]
    assert [k for k, ok in one.items() if not ok] == ["as_written"]
    assert hits == ["6", "7"] and first["row"]["row"] == "not called"
    k8, kat8 = first["row"]["mixed_k8"], first["row"]["hotswap_kat8"]
    # the first set's cost bands, as pushed at 39a5f50 (19:08:25Z)
    first_k8, first_kat8 = (0.020, 0.045), (0.023, 0.049)
    assert k8 > first_k8[1] and kat8 > first_kat8[1]
    assert not first["items"]["4"]["hit"] and not first["items"]["5"]["hit"]
    for text in (
        "The first set was pushed in the scorer at `39a5f50` at 19:08:25Z; the "
        "prediction doc did not exist yet.",
        "Profile v1, pinned to `2a09da5`, started at 19:16:51Z; its quality step "
        "failed (rc 1, a KeyError: the bank was read before its async copies "
        "landed), so it showed no quality figures.",
        "Profile v2, pinned to `72c4b62`, started at 19:45:04Z and ran both the "
        "kernel profile and the quality step; neither profile measured item 7's "
        "token agreement.",
        "After profile v2, the kernel config (4 warps to 16) and every band except "
        "the 0.97 per-adapter top-1 floor and the 5% target were changed, and the "
        "changed set was pushed with this doc at `e475cb6` at 20:00:54Z, before "
        "the scored session.",
        "The session's scorer was first pushed at `39a5f50` (19:08:25Z on "
        "2026-12-22), before any GPU run for this row, with bands for the 4-warp "
        "kernel config. That is the pre-registration.",
        "The roadmap row stays closed as missed. That is not at odds with the "
        'primary call, "not called"',
        "The moved bands were set after seeing a GPU result, so they are not a "
        "pre-registration.",
        f"Its scorer, run unchanged on this session, hits {len(hits)} of 8 items "
        "and does not call the row",
        f"mixed_k8 cost {100 * k8:.2f}% against a band of {100 * first_k8[0]:.1f}% "
        f"to {100 * first_k8[1]:.1f}%, hotswap_kat8 {100 * kat8:.2f}% against "
        f"{100 * first_kat8[0]:.1f}% to {100 * first_kat8[1]:.1f}%",
        f"its bands give {len(hits) + 1} of 8 (items 1, 6 and 7)",
        "| 4 | mixed_k8's cost 2.0% to 4.5% | 3.4% to 5.2% | 5.11% | no | yes |",
        "| 5 | hotswap_kat8's cost 2.3% to 4.9% | 4.0% to 5.8% | 5.51% | no | yes |",
        "| 7 | at least 24 of 32 rows identical to mixed_k's | at least 20 | 24 | yes | yes |",
        "The scored arms ran the tuned kernel config (16 warps) on both banks, "
        "against the unfused fp16 path",
        "the closing session's fused q/k/v arms",
        "the served 4-warp config",
        "memory option, off by default",
        "It makes no speed claim.",
    ):
        assert text in out, text
    assert "quality bands (items 6 and 7) were set after the two" not in out
    assert "had shown the figures" not in out and "Five of eight" not in out
    # the profiles: v1 failed its quality step, v2 at 72c4b62 ran it
    p1 = ROOT / "results" / "lora_int8_profile_t4"
    v1 = json.loads((p1 / "session_v1" / "quality.result.json").read_text())
    v2 = json.loads((p1 / "session_v2" / "quality.result.json").read_text())
    assert v1["rc"] == 1 and v1["pooled"] is None and v2["rc"] == 0
    readme = " ".join((ROOT / "README.md").read_text().split())
    for text in (
        "its arms ran the 16-warp config against the unfused fp16 path, not the "
        "closing session's fused arms or the served 4-warp config",
        "Scored under the bands registered before any GPU run (`39a5f50`), that "
        f"session hits {len(hits)} of 8 items and does not call the row, because it "
        "ran a 16-warp kernel config where 4 warps were registered "
        f"({len(hits) + 1} of 8 with that check set aside; both costs miss their "
        "registered bands).",
        "Its bands were then moved after a GPU profile; under the moved bands it "
        "hits 5 of 8 and the row is missed.",
        "int8's paired gains over fp16 were within noise, and the mixed gain "
        "changed sign between run orders",
        "stays as a memory option, off by default",
        "It makes no speed claim.",
    ):
        assert text in readme, text
    assert "gains over fp16 were within noise and changed sign" not in readme
    assert "0.745x" not in readme
    s = _summary()["session"]["env"]["lora_kernel_cfg"]
    assert s["num_warps"] == 16 and qs.KERNEL_CFG == s
    from server.kernels.lora_delta import DEFAULT_CFG

    assert DEFAULT_CFG["num_warps"] == 4


def test_the_hot_swap_gain_kept_its_sign_and_the_mixed_did_not():
    it = _summary()["items"]
    assert it["2"]["first"] > 0 > it["2"]["second"]
    assert it["3"]["first"] > 0 and it["3"]["second"] > 0
    assert "The mixed gain changed sign between run orders." in _outcome()


def test_the_outcomes_and_readmes_remaining_figures_are_the_files():
    summ = _summary()
    out = _outcome()
    it, rw = summ["items"], summ["row"]
    k8, kat8 = rw["mixed_k8"], rw["hotswap_kat8"]
    assert k8 >= qs.TARGET and kat8 >= qs.TARGET and rw["row"] == "missed"
    q = json.loads((RES / "session" / qs.QUALITY_JSON).read_text())["pooled"]
    sb = q["slot_bytes"]
    u = summ["unscored"]
    lora = [
        u["clock"][k]["timed_mhz"]
        for k in ("base",) + qs.INT8_ARMS + ("mixed_k", "hotswap_kat")
    ]
    prof = json.loads(
        (
            ROOT / "results" / "lora_int8_profile_t4" / "session_v2"
            / "lora_int8_profile_t4.json"
        ).read_text()
    )  # fmt: skip
    m = next(c for c in prof["cells"] if c["M"] == 32 and c["rows"] == "mixed")
    saved = m["fp16_best_ms"]["mean"] - m["int8_best_ms"]["mean"]
    for text in (
        f"| 4 | mixed_k8's cost 2.0% to 4.5% | 3.4% to 5.2% | {100 * k8:.2f}% | no | yes |",
        f"| 5 | hotswap_kat8's cost 2.3% to 4.9% | 4.0% to 5.8% | {100 * kat8:.2f}% "
        "| no | yes |",
        f"0.745x of fp16's at the same config, {saved:.3f} ms less per step",
        f"arms ran their timed parts at {min(lora):.0f} to {max(lora):.0f} MHz",
        f"it halves a slot, {sb['int8'] / 1e6:.2f} MB against {sb['fp'] / 1e6:.2f} MB",
        f"at {q['top1_int8']:.3f} top-1 agreement with fp16",
        "the row needed both costs under 5.0%, and neither was.",
    ):
        assert text in out, text
    readme = " ".join((ROOT / "README.md").read_text().split())
    # against nanoserve in README.md: our costs round up, int8's agreement down
    for text in (
        f"the served costs were {directed(100 * k8, '{:.1f}', 'up')}% with every "
        f"row on its own adapter and {directed(100 * kat8, '{:.1f}', 'up')}% "
        "while hot-swapping",
        f"its top-1 token agrees with fp16's "
        f"{directed(q['top1_int8'], '{:.3f}', 'down')} of the time",
    ):
        assert text in readme, text
    assert it["6"]["hit"]


def test_the_committed_agreement_is_recomputed_from_the_tokens():
    st = json.loads((RES / "session" / qs.STUDY_JSON).read_text())
    t = st["tokens"]
    for c in ("mixed_k8", "hotswap_kat8"):
        a = ls.token_agreement(t[c.replace("8", "")], t[c])
        assert (a["rows"], a["identical"], min(a["first_diff"])) == (32, 24, 14)
        got = st["int8_vs_fp16"][c]
        assert (got["identical"], min(got["first_diff"])) == (24, 14)


def test_the_target_is_strict():
    s = {
        "conditions": {"mixed_k8": {"cost": 0.01}, "hotswap_kat8": {"cost": qs.TARGET}},
        "quality": dict(QUALITY),
    }
    assert qs.row(s, {"hit": True})["row"] == "missed"
    s["conditions"]["hotswap_kat8"]["cost"] = 0.049
    assert qs.row(s, {"hit": True})["row"] == "met"


@pytest.mark.parametrize("off", ["mean", "first", "second"])
def test_a_gain_out_of_band_in_one_place_misses(off):
    band = qs.MIXED_GAIN
    g = {"mean": mid(band), "first": mid(band), "second": mid(band), "n_first": 9}
    assert qs._gain_item(dict(g), band)["hit"]
    g[off] = band[1] + 0.5
    assert not qs._gain_item(g, band)["hit"]
    g[off] = band[0] - 0.5
    assert not qs._gain_item(g, band)["hit"]
