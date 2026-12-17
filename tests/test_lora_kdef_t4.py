"""The delta kernel as the graphed LoRA default on a T4 (docs/lora_kdef_t4.md),
its scorer (bench/lora_kdef_t4_summary.py) on synthetic session directories,
and its Kaggle script (scripts/kaggle_lora_kdef.py), read without running
it."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import pathlib
import re
import subprocess

import pytest

from bench import lora_kdef_t4_summary as lk

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "lora_kdef_t4.md"
SCRIPT = ROOT / "scripts" / "kaggle_lora_kdef.py"
OLD = ROOT / "results" / "lora_graphs_t4" / "session" / "lora_study_t4_graphs.json"
REF = "0123456789ab"
SHA = REF + "c" * 28
# The prediction is frozen once pushed: its byte length at the push, and a
# test that the pushed text is a byte prefix of the doc.
PREDICTION_BYTES = 4975
PUSHED = "841eac04d10df82151e2cab7c63c435a9b7033a0"
RES = ROOT / "results" / "lora_kdef_t4"

# a session as predicted: plain model 1,200 tok/s at 1,320 MHz, the kernel
# arms at a lower clock, the two-matmul arms at a higher one
COSTS = {
    "base": 0.0,
    "idle": 0.20,
    "mixed": 0.25,
    "hotswap": 0.27,
    "idle_k": 0.05,
    "mixed_k": 0.06,
    "hotswap_k": 0.08,
}
MHZ = {
    "base": 1320.0,
    "idle": 1350.0,
    "mixed": 1350.0,
    "hotswap": 1350.0,
    "idle_k": 1250.0,
    "mixed_k": 1250.0,
    "hotswap_k": 1250.0,
}
RUNS = 5
STEPS = RUNS * 127


def _gpu(mhz, power=62.0, share=0.8):
    return {
        "n": 12,
        "sm_mhz_min": mhz - 100,
        "sm_mhz_mean": mhz,
        "sm_mhz_max": mhz + 100,
        "power_w_mean": power,
        "power_w_max": 70.0,
        "throttle_seen": ["sw_power_cap"],
        "throttle_share": share,
    }


def _study(base, costs, mhz, gpu=None, valid=True, cfg=None, args=None):
    """gpu(cond, run) -> the gate's gpu_during, or "drop" for no gate."""
    conds, gates = {}, []
    for c, cost in costs.items():
        mean = base * (1 - cost)
        conds[c] = {
            "tok_s": [mean] * RUNS,
            "mean": mean,
            "min": mean,
            "max": mean,
            "cost_vs_base": cost,
            "within_noise": False,
            "delta_launches": {"kernel": 0, "reference": 0},
            "decode_steps": {"graph": STEPS, "eager": 0},
        }
    for run in range(RUNS):
        for c in costs:
            g = _gpu(mhz[c]) if gpu is None else gpu(c, run)
            if g == "drop":
                continue
            gates.append({"run": run, "cond": c, "gpu_during": g})
    return {
        "valid": valid,
        "invalid_reason": None if valid is True else "a condition fell back",
        "env": {
            "git": SHA[:7],
            "git_dirty": False,
            "graphs": True,
            "graphs_captured": True,
            "row_gates": gates,
            "lora_kernel_cfg": dict(lk.KERNEL_CFG) if cfg is None else cfg,
        },
        "args": dict(lk.ARGS, adapters=50, rank=16, label="t4_kdef") | (args or {}),
        "swaps_per_run": 15,
        "conditions": conds,
    }


def _write(
    d: pathlib.Path,
    costs=None,
    mhz=None,
    gpu=None,
    base=1200.0,
    setup=None,
    tests=None,
    rc=0,
    valid=True,
    drop=(),
    args=None,
    cfg=None,
):
    """A session out directory; costs and mhz override COSTS and MHZ per
    condition (a cost of None drops the condition)."""
    d.mkdir(parents=True, exist_ok=True)
    w = lambda n, o: (d / n).write_text(json.dumps(o))  # noqa: E731
    w(
        "setup.result.json",
        {"sha": SHA, "dirty": "", "rc_uv": 0, "rc_clone": 0, "rc_checkout": 0}
        | {"rc_sync": 0, "torch": "2.15.0", "triton": "3.9.0", "gpu": "Tesla T4"}
        | (setup or {}),
    )
    w(
        "tests.result.json",
        {"rc": 0, "ok": True, "last": "67 passed in 36s", "failed": []} | (tests or {}),
    )
    w("graphs.result.json", {"rc": rc, "minutes": 6.0})
    c = {k: v for k, v in (COSTS | (costs or {})).items() if v is not None}
    w(lk.STUDY_JSON, _study(base, c, MHZ | (mhz or {}), gpu, valid, cfg, args))
    for n in drop:
        (d / n).unlink()
    return d


def _sum(tmp_path, **kw):
    return lk.summarize(str(_write(tmp_path / "s", **kw)), REF)


def _hits(s):
    return {k: v["hit"] for k, v in s["items"].items()}


def test_a_session_as_predicted_hits_every_item(tmp_path):
    s = _sum(tmp_path)
    assert _hits(s) == {str(i): True for i in range(1, 8)}
    assert s["row"] == {"row": "missed", "mixed_k": 0.06, "hotswap_k": 0.08}
    assert s["items"]["6"]["mhz"] == {
        "base": 1320.0,
        "idle_k": 1250.0,
        "mixed_k": 1250.0,
        "hotswap_k": 1250.0,
    }
    assert all(s["items"]["1"]["checks"].values())


@pytest.mark.parametrize(
    "item, cond, cost, hit",
    [
        # item 2, idle_k: 3% to 8%
        ("2", "idle_k", 0.03, True),
        ("2", "idle_k", 0.08, True),
        ("2", "idle_k", 0.0299, False),
        ("2", "idle_k", 0.0801, False),
        # item 3, mixed_k: 4% to 8%
        ("3", "mixed_k", 0.04, True),
        ("3", "mixed_k", 0.08, True),
        ("3", "mixed_k", 0.0399, False),
        ("3", "mixed_k", 0.0801, False),
        # item 4, hotswap_k: 6% to 11%
        ("4", "hotswap_k", 0.06, True),
        ("4", "hotswap_k", 0.11, True),
        ("4", "hotswap_k", 0.0599, False),
        ("4", "hotswap_k", 0.1101, False),
        # item 5, idle: at least 15%
        ("5", "idle", 0.15, True),
        ("5", "idle", 0.1499, False),
        ("5", "idle", -0.01, False),
    ],
)
def test_each_band_edge_is_inclusive(tmp_path, item, cond, cost, hit):
    s = _sum(tmp_path, costs={cond: cost})
    assert s["items"][item]["hit"] is hit
    assert s["items"][item][cond] == cost
    assert s["items"]["1"]["hit"]


@pytest.mark.parametrize(
    "mk, hk, row",
    [
        (0.0499, 0.0499, "met"),
        (-0.01, 0.0, "met"),
        (0.05, 0.0, "missed"),
        (0.0, 0.05, "missed"),
        (0.0499, 0.0501, "missed"),
        (0.0501, 0.0499, "missed"),
        (0.06, 0.08, "missed"),
    ],
)
def test_the_row_is_met_only_with_both_kernel_arms_under_5_pct(tmp_path, mk, hk, row):
    s = _sum(tmp_path, costs={"mixed_k": mk, "hotswap_k": hk})
    assert s["items"]["1"]["hit"] and s["row"]["row"] == row
    assert s["items"]["7"] == {"hit": row == "missed", "row": row}


def _not_called(s):
    assert not s["items"]["1"]["hit"]
    assert s["row"]["row"] == "not called"
    assert s["items"]["7"] == {"hit": False, "row": "not called"}
    assert s["clock"]["adjusted_under_5_while_measured_not"] is False


@pytest.mark.parametrize(
    "name",
    ["setup.result.json", "tests.result.json", "graphs.result.json", lk.STUDY_JSON],
)
def test_a_missing_file_is_not_called_and_does_not_raise(tmp_path, name):
    # the kernel arms under 5%: a valid session would be met
    _not_called(_sum(tmp_path, costs={"mixed_k": 0.01, "hotswap_k": 0.01}, drop=[name]))


def test_an_empty_or_broken_directory_is_not_called(tmp_path):
    (tmp_path / "e").mkdir()
    _not_called(lk.summarize(str(tmp_path / "e"), REF))
    _not_called(lk.summarize(str(tmp_path / "nowhere"), REF))
    d = _write(tmp_path / "b")
    for text in (
        '{"conditions": {"base": [1, 2]',
        '{"conditions": [], "args": 3, "env": null}',
        '{"conditions": {"base": {"mean": "x"}}}',
        '{"env": {"row_gates": [1, null, {"run": null, "cond": "base"}]}}',
        '{"env": {"row_gates": {"x": 1}}, "args": {"runs": true}}',
        "[1, 2]",
    ):
        (d / lk.STUDY_JSON).write_text(text)
        _not_called(lk.summarize(str(d), REF))


@pytest.mark.parametrize(
    "kw",
    [
        {"setup": {"dirty": " M server/lora.py"}},
        {"setup": {"dirty": None}},
        {"setup": {"sha": "f" * 40}},
        {"setup": {"sha": None}},
        {"setup": {"rc_sync": 1}},
        {"setup": {"rc_uv": None}},
        {"tests": {"ok": False}},
        {"tests": {"rc": 1}},
        {"tests": {"ok": "true"}},
        {"rc": 1},
        {"rc": 124},
        {"rc": None},
        # the study says its numbers are not the graphed path
        {"valid": False},
        {"valid": None},
        {"valid": "true"},
        {"valid": 1},
        # not the session as written
        {"args": {"runs": 3}},
        {"args": {"graphs": False}},
        {"args": {"kernel_ab": False}},
        {"args": {"batch": 16}},
        {"args": {"model": "Qwen/Qwen2.5-0.5B-Instruct"}},
        {"cfg": {"block_k": 128, "block_n": 256, "n_split": 0, "num_warps": 4}},
        {"cfg": {}},
        # a condition missing or without its numbers
        {"costs": {"idle_k": None}},
        {"costs": {"hotswap_k": None}},
    ],
)
def test_a_session_not_as_written_is_not_called(tmp_path, kw):
    kw = {"costs": {"mixed_k": 0.01, "hotswap_k": 0.01}} | kw
    if "costs" in kw and set(kw["costs"]) - {"mixed_k", "hotswap_k"}:
        kw["costs"] = {"mixed_k": 0.01, "hotswap_k": 0.01} | kw["costs"]
    _not_called(_sum(tmp_path, **kw))


def test_the_valid_check_and_the_reason_are_reported(tmp_path):
    s = _sum(tmp_path, valid=False)
    assert s["items"]["1"]["checks"] == {
        k: k != "valid" for k in s["items"]["1"]["checks"]
    }
    assert s["session"]["invalid_reason"] == "a condition fell back"


def test_the_ref_must_prefix_the_setup_sha(tmp_path):
    d = str(_write(tmp_path / "s"))
    assert lk.summarize(d, REF)["items"]["1"]["hit"]
    assert lk.summarize(d, SHA)["items"]["1"]["hit"]
    for ref in ("", "0123456789ac", SHA + "0"):
        assert not lk.summarize(d, ref)["items"]["1"]["checks"]["sha"], ref


def test_items_2_to_6_are_scored_whatever_item_1(tmp_path):
    s = _sum(tmp_path, setup={"dirty": "?? x"})
    assert _hits(s) == {"1": False, "7": False} | {str(i): True for i in range(2, 7)}


# --- item 6: the clocks -------------------------------------------------------


@pytest.mark.parametrize("arm", lk.KERNEL_ARMS)
@pytest.mark.parametrize("mhz, hit", [(1319.9, True), (1320.0, False), (1400, False)])
def test_item_6_needs_each_kernel_arm_below_the_plain_model(tmp_path, arm, mhz, hit):
    s = _sum(tmp_path, mhz={arm: mhz})
    assert s["items"]["6"]["hit"] is hit
    assert s["items"]["1"]["hit"] and s["row"]["row"] == "missed"


def test_item_6_ignores_the_two_matmul_arms_clocks(tmp_path):
    s = _sum(tmp_path, mhz={"idle": 1000.0, "mixed": 2000.0, "hotswap": 1320.0})
    assert s["items"]["6"]["hit"]


def test_a_clock_is_the_mean_of_its_runs_sm_clocks(tmp_path):
    per_run = {"base": [1300, 1340, 1320, 1310, 1330], "mixed_k": [1200, 1350] * 3}
    s = _sum(
        tmp_path,
        gpu=lambda c, r: _gpu(per_run.get(c, [MHZ[c]] * RUNS)[r], 60 + r, r / 10),
    )
    assert s["items"]["6"]["mhz"]["base"] == pytest.approx(1320.0)
    # 1200, 1350, 1200, 1350, 1200: a mean of 1260, below the base's 1320,
    # though two of its runs ran faster than every base run
    assert s["items"]["6"]["mhz"]["mixed_k"] == pytest.approx(1260.0)
    assert s["items"]["6"]["hit"]
    c = s["clock"]["conditions"]["mixed_k"]
    assert c["power_w"] == pytest.approx(62.0)
    assert c["throttle_share"] == pytest.approx(0.2)


@pytest.mark.parametrize("arm", ["base", *lk.KERNEL_ARMS])
@pytest.mark.parametrize(
    "broken",
    [
        None,  # no nvidia-smi: GpuWatch.summary() is None
        "drop",  # no gate for that run at all
        {"n": 0},  # no sm_mhz_mean
        {"sm_mhz_mean": None, "power_w_mean": 60.0},
        {"sm_mhz_mean": float("nan")},
        {"sm_mhz_mean": "1200"},
    ],
)
def test_a_missing_clock_sample_fails_item_6(tmp_path, arm, broken):
    s = _sum(tmp_path, gpu=lambda c, r: broken if (c, r) == (arm, 3) else _gpu(MHZ[c]))
    assert s["items"]["6"]["hit"] is False
    assert s["items"]["6"]["mhz"][arm] is None
    assert s["clock"]["conditions"][arm]["adjusted_cost"] is None
    # the measured items do not depend on the clock
    assert s["items"]["1"]["hit"] and s["row"]["row"] == "missed"


def test_a_duplicated_run_or_a_missing_one_is_a_missing_sample(tmp_path):
    d = _write(tmp_path / "s")
    st = json.loads((d / lk.STUDY_JSON).read_text())
    gates = st["env"]["row_gates"]
    i = next(k for k, g in enumerate(gates) if g["cond"] == "mixed_k" and g["run"] == 4)
    gates[i]["run"] = 0
    (d / lk.STUDY_JSON).write_text(json.dumps(st))
    s = lk.summarize(str(d), REF)
    assert s["items"]["6"]["mhz"]["mixed_k"] is None and not s["items"]["6"]["hit"]
    del gates[i]
    (d / lk.STUDY_JSON).write_text(json.dumps(st))
    s = lk.summarize(str(d), REF)
    assert s["session"]["gpu"]["mixed_k"]["runs"] == 4
    assert s["items"]["6"]["mhz"]["mixed_k"] is None and not s["items"]["6"]["hit"]


# --- unscored: the clock-adjusted cost ------------------------------------------


def test_the_clock_adjusted_cost_by_hand():
    # 900 tok/s at 1,200 MHz against 1,000 at 1,500: 0.75 against 0.667 tok/s
    # per MHz, 12.5% more work per clock
    assert lk.adjusted_cost(900.0, 1200.0, 1000.0, 1500.0) == pytest.approx(-0.125)
    # 950 at 1,500 against 1,000 at 1,500: the measured cost, 5%
    assert lk.adjusted_cost(950.0, 1500.0, 1000.0, 1500.0) == pytest.approx(0.05)
    # 800 at 1,600 against 1,000 at 1,000: 1 - 0.5 / 1.0
    assert lk.adjusted_cost(800.0, 1600.0, 1000.0, 1000.0) == pytest.approx(0.5)
    for bad in ((None, 1.0, 1.0, 1.0), (1.0, 0.0, 1.0, 1.0), (1.0, 1.0, 0.0, 1.0)):
        assert lk.adjusted_cost(*bad) is None


def test_the_clock_report_on_a_hand_made_session(tmp_path):
    # base 1,000 tok/s at 1,500 MHz; mixed_k costs 10% at 1,200 MHz
    s = _sum(
        tmp_path,
        base=1000.0,
        costs={"mixed_k": 0.10},
        mhz={"base": 1500.0, "mixed_k": 1200.0},
    )
    c = s["clock"]["conditions"]
    assert c["mixed_k"]["cost"] == 0.10
    assert c["mixed_k"]["adjusted_cost"] == pytest.approx(-0.125)
    assert c["base"]["adjusted_cost"] == pytest.approx(0.0)
    # hotswap_k: 920 tok/s at 1,250 MHz
    assert c["hotswap_k"]["adjusted_cost"] == pytest.approx(
        1 - (920 / 1250) / (1000 / 1500)
    )
    assert c["mixed_k"]["mhz"] == 1200.0 and c["mixed_k"]["power_w"] == 62.0
    assert c["mixed_k"]["throttle_share"] == pytest.approx(0.8)
    assert list(c) == list(lk.CONDITIONS)


@pytest.mark.parametrize(
    "kw, row, flag",
    [
        # measured 6% and 8% at 1,250 MHz against 1,320: adjusted 0.7% and 2.8%
        ({}, "missed", True),
        # the same clocks: the adjusted costs are the measured ones
        ({"mhz": {"mixed_k": 1320.0, "hotswap_k": 1320.0}}, "missed", False),
        # one adjusted at 5% or more: hotswap_k 8% at 1,300 MHz is 6.6%
        ({"mhz": {"hotswap_k": 1300.0}}, "missed", False),
        # the measured row met: nothing to say
        ({"costs": {"mixed_k": 0.04, "hotswap_k": 0.04}}, "met", False),
        # not called: nothing to say
        ({"valid": False}, "not called", False),
        # a clock missing: no adjusted cost
        (
            {"gpu": lambda c, r: None if c == "mixed_k" else _gpu(MHZ[c])},
            "missed",
            False,
        ),
    ],
)
def test_adjusted_under_5_while_measured_not(tmp_path, kw, row, flag):
    s = _sum(tmp_path, **kw)
    assert s["row"]["row"] == row
    assert s["clock"]["adjusted_under_5_while_measured_not"] is flag


def test_the_flag_needs_both_adjusted_costs_under_5_pct(tmp_path):
    # mixed_k measured 6% at 1,320 (adjusted 6%), hotswap_k well under
    s = _sum(tmp_path, mhz={"mixed_k": 1320.0, "hotswap_k": 1100.0})
    c = s["clock"]["conditions"]
    assert c["mixed_k"]["adjusted_cost"] == pytest.approx(0.06)
    assert c["hotswap_k"]["adjusted_cost"] < 0.05
    assert s["clock"]["adjusted_under_5_while_measured_not"] is False


def test_the_clocks_of_the_last_session_read_as_its_samples():
    """The real gate shapes (results/lora_graphs_t4, six conditions)."""
    st = json.loads(OLD.read_text())
    got = lk.samples(st)
    for c in ("base", "mixed_k", "hotswap_k"):
        xs = [g["gpu_during"] for g in st["env"]["row_gates"] if g["cond"] == c]
        assert len(xs) == 5
        assert got[c]["mhz"] == pytest.approx(sum(x["sm_mhz_mean"] for x in xs) / 5)
        assert got[c]["power_w"] == pytest.approx(
            sum(x["power_w_mean"] for x in xs) / 5
        )
    assert got["idle_k"] == {
        "mhz": None,
        "power_w": None,
        "throttle_share": None,
        "runs": 0,
    }


def test_the_cli_writes_the_summary(tmp_path, capsys):
    d = _write(tmp_path / "s")
    out = tmp_path / "summary.json"
    assert lk.main([str(d), "--ref", REF, "--out", str(out)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == {
        "items": {str(i): True for i in range(1, 8)},
        "row": "missed",
        "adjusted_under_5_while_measured_not": True,
    }
    assert json.loads(out.read_text())["row"]["row"] == "missed"


# --- the doc ------------------------------------------------------------


def _doc() -> str:
    raw = DOC.read_bytes()
    return raw[:PREDICTION_BYTES].decode()


def _rows() -> list[tuple[str, str]]:
    return re.findall(r"^\| (\d) +\| (.*?) +\|$", _doc(), re.M)


def test_the_docs_table_has_the_scorers_items():
    rows = _rows()
    assert [n for n, _ in rows] == [str(i) for i in range(1, 8)]
    s = lk.summarize(str(ROOT / "nowhere"), REF)
    assert list(s["items"]) == [n for n, _ in rows]


def test_the_doc_states_the_scorers_bands():
    rows = dict(_rows())
    pct = lambda b: f"{100 * b[0]:.0f}% to {100 * b[1]:.0f}%"  # noqa: E731
    assert 'writes `"valid": true`' in rows["1"]
    assert "(idle_k): " + pct(lk.IDLE_K) in rows["2"]
    assert "(mixed_k): " + pct(lk.MIXED_K) in rows["3"]
    assert "(hotswap_k): " + pct(lk.HOTSWAP_K) in rows["4"]
    assert f"(idle): at least {100 * lk.IDLE_MIN:.0f}%" in rows["5"]
    assert rows["6"] == "each kernel arm's clock is below the plain model's"
    assert rows["7"] == "the row: missed"
    flat = " ".join(_doc().split())
    assert f"mixed_k and hotswap_k costs are both under {100 * lk.TARGET:.1f}%" in flat
    assert f"either is {100 * lk.TARGET:.1f}% or more" in flat
    assert "**not called**: item 1 fails" in flat
    assert "A condition's clock is the mean of its runs' mean SM clocks." in flat
    assert "one minus the arm's tokens/s per MHz over the plain model's" in flat
    assert "If the adjusted costs of mixed_k and hotswap_k are both under 5%" in flat
    conds = re.search(r"the seven conditions \(([^)]*)\)", flat).group(1)
    assert tuple(conds.split(", ")) == lk.CONDITIONS


# --- the Kaggle script, read without running it ---------------------------


def _consts() -> dict:
    tree = ast.parse(SCRIPT.read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, ast.Name):
                try:
                    out[t.id] = ast.literal_eval(node.value)
                except ValueError:
                    out[t.id] = ast.unparse(node.value)
    return out


def _script():
    spec = importlib.util.spec_from_file_location("kaggle_lora_kdef", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # main() is behind __name__ == "__main__"
    return mod


def test_the_script_runs_the_docs_study():
    k = _consts()
    flat = " ".join(_doc().split())
    lines = SCRIPT.read_text().splitlines()
    assert 'SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")' in lines
    doc_cmd = re.search(r"`bench\.lora_study (--device cuda --graphs [^`]*)`", flat)
    assert doc_cmd.group(1) == "--device cuda --graphs --kernel-ab --batch 32 --runs 5"
    assert "`Qwen/Qwen2.5-1.5B-Instruct`" in flat
    assert _script().study_cmd() == (
        ".venv/bin/python -m bench.lora_study --device cuda "
        "--model Qwen/Qwen2.5-1.5B-Instruct --graphs --kernel-ab --batch 32 "
        "--runs 5 --label t4_kdef --out /kaggle/working/out/lora_study_t4_kdef.json"
    )
    assert k["GRAPHS_JSON"] == lk.STUDY_JSON
    assert k["BUNDLE"] == "/kaggle/working/nanoserve_lora_kdef_t4.tar.gz"
    # step 2: the four test files, each in the repo
    files = re.findall(r"`(tests/test_lora\w*\.py)`", flat)
    assert files == [
        "tests/test_lora_graphs.py",
        "tests/test_lora_study.py",
        "tests/test_lora_delta.py",
        "tests/test_lora.py",
    ]
    assert k["TESTS"] == ".venv/bin/python -m pytest -q -rs " + " ".join(files)
    assert all((ROOT / f).exists() for f in files)
    assert k["CAPS_S"] == {"tests": 600, "graphs": 1800}
    # setup, tests, graphs: no eager part
    src = SCRIPT.read_text()
    assert re.findall(r'emit\(\s*"(\w+)"', src) == [
        "graphs",
        "setup",
        "tests",
        "summary",
    ]
    assert "eager" not in k and "EAGER_ARGS" not in src
    for key in lk.SETUP_RCS:
        assert f'"{key}"' in src, key


def test_the_study_parses_the_scripts_args_as_the_scorer_wants():
    from bench import lora_study as ls

    a = ls.parse_args([*_consts()["GRAPHS_ARGS"].split(), "--out", "/x/y.json"])
    assert {f: getattr(a, f) for f in lk.ARGS} == lk.ARGS
    assert a.out == "/x/y.json" and a.adapters == 50 and a.rank == 16
    assert ls.conditions(a.kernel_ab) == lk.CONDITIONS
    assert tuple(ls.KERNEL_CONDITIONS) == lk.KERNEL_ARMS


def test_the_script_sets_the_docs_kernel_config_and_not_the_switch():
    k = _consts()
    flat = " ".join(_doc().split())
    m = re.search(
        r"\(`block_k (\d+), block_n (\d+), n_split (\d+), num_warps (\d+)`\)", flat
    )
    doc_cfg = dict(zip(("block_k", "block_n", "n_split", "num_warps"), m.groups()))
    assert k["KERNEL_CFG"] == {n: int(v) for n, v in doc_cfg.items()} == lk.KERNEL_CFG
    src = SCRIPT.read_text()
    assert 'env={"NANOSERVE_LORA_KERNEL_CFG": json.dumps(KERNEL_CFG)}' in src
    # the study sets the kernel per condition: the switch is never set here,
    # and a stray one is unset before anything runs
    assert "NANOSERVE_LORA_KERNEL=" not in src
    assert not re.search(r"NANOSERVE_LORA_KERNEL(?!_CFG)\W{0,3}\s*[:=]", src)
    for setter in ("environ.setdefault", "environ.update", "putenv"):
        assert setter not in src, setter
    assert not re.search(r"environ\[[^\]]*\]\s*=", src)
    assert "NANOSERVE_LORA_KERNEL" in k["UNSET"]
    from server.kernels import lora_delta

    old = lora_delta.os.environ.get("NANOSERVE_LORA_KERNEL_CFG")
    try:
        lora_delta.os.environ["NANOSERVE_LORA_KERNEL_CFG"] = json.dumps(k["KERNEL_CFG"])
        assert lora_delta.cfg_from_env() == lk.KERNEL_CFG
    finally:
        if old is None:
            lora_delta.os.environ.pop("NANOSERVE_LORA_KERNEL_CFG")
        else:
            lora_delta.os.environ["NANOSERVE_LORA_KERNEL_CFG"] = old


def test_the_scripts_sh_keeps_the_commands_rc(tmp_path):
    k = _script()
    log = tmp_path / "x.log"
    assert k.sh("echo hi; exit 3", 30, cwd=str(tmp_path), log=str(log)) == 3
    assert log.read_text() == "hi\n"
    assert k.sh("false | cat", 30, cwd=str(tmp_path), log=str(log)) == 1
    assert k.sh("true", 30, cwd=str(tmp_path), log=str(log)) == 0
    assert k.sh("sleep 5", 0.5, cwd=str(tmp_path)) == 124


def test_the_scripts_table_carries_the_steps_and_the_clocks():
    k = _script()
    cols = k.STUDY_COLS.split(",")
    d = _study(1200.0, COSTS, MHZ)
    rows = k.study_rows(d)
    assert list(rows) == list(COSTS)
    r = dict(zip(cols, rows["mixed_k"]))
    assert r["graph_steps"] == STEPS and r["eager_steps"] == 0
    assert r["cost_pct"] == 6.0 and r["mean"] == pytest.approx(1128.0)
    assert r["sm_mhz"] == 1250.0 and r["power_w"] == 62.0
    # a run without a sample: that condition's clock is None, the others not
    d = _study(1200.0, COSTS, MHZ, gpu=lambda c, r: None if c == "idle_k" else _gpu(1))
    rows = k.study_rows(d)
    assert dict(zip(cols, rows["idle_k"]))["sm_mhz"] is None
    assert dict(zip(cols, rows["base"]))["sm_mhz"] == 1.0
    # the last session's real file: the same means the scorer reads
    old = json.loads(OLD.read_text())
    got = lk.samples(old)
    for c, row in k.study_rows(old).items():
        assert dict(zip(cols, row))["sm_mhz"] == round(got[c]["mhz"], 1)
        assert dict(zip(cols, row))["power_w"] == round(got[c]["power_w"], 1)
    assert k.study_rows({"missing": "x"}) == {}


def test_the_script_refuses_a_sha_that_is_not_40_hex(monkeypatch):
    k = _script()
    assert k.SHA == "__SHA__" or re.fullmatch(r"[0-9a-f]{40}", k.SHA)
    monkeypatch.setattr(k, "SHA", "__SHA__")
    monkeypatch.setattr(k.os, "makedirs", lambda *a, **kw: pytest.fail("ran"))
    with pytest.raises(SystemExit, match="40-hex"):
        k.main()


# --- the session --------------------------------------------------------


def _session_study():
    return json.loads((RES / "session" / "lora_study_t4_kdef.json").read_text())


def test_the_pushed_prediction_is_a_prefix():
    pushed = subprocess.run(
        ["git", "show", f"{PUSHED}:docs/lora_kdef_t4.md"],
        cwd=ROOT,
        capture_output=True,
    )
    if pushed.returncode:
        pytest.skip("shallow checkout")
    assert len(pushed.stdout) == PREDICTION_BYTES
    assert DOC.read_bytes().startswith(pushed.stdout)


def test_the_summary_is_the_scorer_on_the_session():
    setup = json.loads((RES / "session" / "setup.result.json").read_text())
    assert (
        setup["sha"] == PUSHED and setup["sha_pinned"] == PUSHED and not setup["dirty"]
    )
    got = json.loads(json.dumps(lk.summarize(str(RES / "session"), PUSHED[:12])))
    assert got == json.loads((RES / "summary.json").read_text())
    assert {k: v["hit"] for k, v in got["items"].items()} == {
        str(i): True for i in range(1, 8)
    }
    assert got["row"]["row"] == "missed"
    assert got["clock"]["adjusted_under_5_while_measured_not"] is True


def test_the_outcome_states_what_the_files_show():
    raw = DOC.read_text()
    d = " ".join(raw[raw.index("## 2026-12-17: the outcome") :].split())
    c = _session_study()["conditions"]
    k = json.loads((RES / "summary.json").read_text())["clock"]["conditions"]

    def pct(x):
        return f"{100 * c[x]['cost_vs_base']:.1f}%"

    def rng(x):
        return f"{c[x]['min']:,.1f} to {c[x]['max']:,.1f}"

    assert "Seven of seven." in d
    assert (
        f"cost {pct('mixed_k')} through the delta kernel ({c['mixed_k']['mean']:,.1f} tokens/s, {rng('mixed_k')}, against {c['base']['mean']:,.1f}, {rng('base')},"
        in d
    )
    assert f"{pct('hotswap_k')} while hot-swapping ({c['hotswap_k']['mean']:,.1f})" in d
    over = [100 * c[x]["cost_vs_base"] - 5 for x in ("mixed_k", "hotswap_k")]
    assert f"{over[0]:.1f} points over 5%" in d
    assert f"{over[1]:.1f} points over while hot-swapping" in d
    # the base rows through the kernel: their runs overlap the plain model's,
    # though their mean sits below its slowest run (so not "within" it)
    assert c["idle_k"]["within_noise"] and c["idle_k"]["min"] <= c["base"]["max"]
    assert c["idle_k"]["mean"] < c["base"]["min"]
    assert "run-to-run range" not in d
    assert (
        f"rows on the base model cost {pct('idle_k')} ({c['idle_k']['mean']:,.1f} tokens/s, {rng('idle_k')}), its runs overlapping the plain model's range, against {pct('idle')} on the two matmuls ({c['idle']['mean']:.1f})"
        in d
    )
    assert (
        f"costs {pct('mixed')} with every row on a different adapter and {pct('hotswap')} while hot-swapping"
        in d
    )
    ch = [
        f"{100 * c[x]['vs_matmul']['change']:.1f}%"
        for x in ("idle_k", "mixed_k", "hotswap_k")
    ]
    assert f"the kernel is {ch[0]}, {ch[1]} and {ch[2]} faster" in d
    # the clocks and the adjusted costs
    mhz = {x: f"{k[x]['mhz']:,.0f}" for x in k}
    assert (
        f"{mhz['idle_k']}, {mhz['mixed_k']} and {mhz['hotswap_k']} MHz against {mhz['base']}"
        in d
    )
    lo = min(k[x]["mhz"] for x in ("idle_k", "mixed_k", "hotswap_k"))
    hi = max(k[x]["mhz"] for x in ("idle_k", "mixed_k", "hotswap_k"))
    assert (
        f"lower mean clock ({lo:,.0f} to {hi:,.0f} MHz) than the plain model ({mhz['base']})"
        in d
    )
    lo = min(k[x]["mhz"] for x in ("idle", "mixed", "hotswap"))
    hi = max(k[x]["mhz"] for x in ("idle", "mixed", "hotswap"))
    assert f"the two-matmul arms ({lo:,.0f} to {hi:,.0f})" in d
    adj = [
        f"{100 * k[x]['adjusted_cost']:.1f}%"
        for x in ("mixed_k", "hotswap_k", "idle_k")
    ]
    assert all(k[x]["adjusted_cost"] < 0 for x in ("mixed_k", "hotswap_k", "idle_k"))
    assert f"{adj[0]} and {adj[1]}, and {adj[2]} for idle_k" in d
    assert (
        "the adjusted costs of mixed_k and hotswap_k are both under 5% while the measured ones are not"
        in d
    )
    # per run: the throttle share, its one reason, the power
    gates = [g["gpu_during"] for g in _session_study()["env"]["row_gates"]]
    assert {r for g in gates for r in g["throttle_seen"]} == {"sw_power_cap"}
    sh = [g["throttle_share"] for g in gates]
    w = [g["power_w_mean"] for g in gates]
    assert (
        f"in {100 * min(sh):.0f}% to {100 * max(sh):.0f}% of each run's clock samples"
        in d
    )
    assert f"a mean of {min(w):.0f} to {max(w):.0f} W per run" in d
    # every timed decode step replayed, in every condition
    assert all(r["decode_steps"] == {"graph": 635, "eager": 0} for r in c.values())
    assert "635 of 635 in each condition" in d
    # each condition's first run was its fastest and its highest-clocked,
    # and its first two runs fall in the first two rounds of the rotation
    assert all(r["tok_s"][0] == max(r["tok_s"]) for r in c.values())
    rows = _session_study()["env"]["row_gates"]
    clk = {}
    for r in rows:
        clk.setdefault(r["cond"], {})[r["run"]] = r["gpu_during"]["sm_mhz_mean"]
    assert all(v[0] == max(v.values()) for v in clk.values())
    assert "both its fastest and its highest-clocked" in d
    assert {r["cond"] for r in rows if r["run"] < 2} == set(c)
    assert all(rows.index(r) < 2 * len(c) for r in rows if r["run"] < 2)
    assert "every position" not in d
    assert "first two runs fall in those two rounds" in d
    # log tokens/s against log clock within each condition, across its runs
    slope = {}
    for x, v in c.items():
        lx = [math.log(clk[x][i]) for i in range(len(v["tok_s"]))]
        ly = [math.log(s) for s in v["tok_s"]]
        mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
        slope[x] = sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum(
            (a - mx) ** 2 for a in lx
        )
    assert (
        f"is {min(slope.values()):.2f} to {max(slope.values()):.2f} "
        f"({slope['base']:.2f} for the plain model, {slope['mixed_k']:.2f} for mixed_k)"
    ) in d
    assert "As I read it, not measured" in d and "account for" not in d
    temps = [g["temp_c_max"] for g in gates]
    assert f"from {temps[0]:.0f} C to {max(temps):.0f} C" in d
    # against the earlier session
    old = json.loads(OLD.read_text())["conditions"]["base"]["mean"]
    assert (
        f"ran {100 * (1 - c['base']['mean'] / old):.1f}% slower here than there ({old:,.1f})"
        in d
    )
    tests = json.loads((RES / "session" / "tests.result.json").read_text())
    assert tests["last"].startswith("78 passed") and "78 CUDA tests passed" in d
