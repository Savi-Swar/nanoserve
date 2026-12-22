"""bench/lora_int8_t4_summary.py on hand-made sessions, the prediction doc
(docs/lora_int8_t4.md) against the scorer's bands, and the Kaggle script
(scripts/kaggle_lora_int8.py), read without running it."""

from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

from bench import lora_int8_t4_summary as qs
from bench import lora_study as ls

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
