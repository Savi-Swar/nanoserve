"""The multi-LoRA CUDA-graph prediction on a T4 (docs/lora_graphs_t4.md),
its scorer (bench/lora_graphs_t4_summary.py) on synthetic session
directories, and its Kaggle script (scripts/kaggle_lora_graphs.py), read
without running it."""

from __future__ import annotations

import ast
import importlib.util
import json
import pathlib
import re
import subprocess

import pytest

from bench import lora_graphs_t4_summary as lg

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "lora_graphs_t4.md"
SCRIPT = ROOT / "scripts" / "kaggle_lora_graphs.py"
REF = "0123456789ab"
SHA = REF + "c" * 28
# The prediction is frozen once pushed: set to its byte length after the
# push, with a test that the pushed text is a byte prefix of the doc.
PREDICTION_BYTES = 5027  # the doc as pushed at 87ab77b, before the session

# a session as predicted: graphed base 1,200 tok/s over an eager 1,000
COSTS = {
    "base": 0.0,
    "idle": 0.06,
    "mixed": 0.15,
    "hotswap": 0.18,
    "mixed_k": 0.09,
    "hotswap_k": 0.11,
}
STEPS = 5 * 127  # five timed runs of 127 decode steps each


def _study(base, costs, steps, graphs, runs, cfg=None):
    conds = {}
    for c, cost in costs.items():
        mean = base * (1 - cost)
        g, e = steps(c)
        conds[c] = {
            "tok_s": [mean] * runs,
            "mean": mean,
            "min": mean,
            "max": mean,
            "cost_vs_base": cost,
            "within_noise": False,
            "delta_launches": {"kernel": 0, "reference": 0},
            "decode_steps": {"graph": g, "eager": e},
        }
    return {
        "env": {
            "git": SHA[:7],
            "git_dirty": False,
            "graphs": graphs,
            "graphs_captured": graphs,
            "lora_kernel_cfg": dict(lg.KERNEL_CFG) if cfg is None else cfg,
        },
        "args": {"graphs": graphs, "kernel_ab": True, "batch": 32, "runs": runs},
        "swaps_per_run": 16,
        "conditions": conds,
    }


def _write(
    d: pathlib.Path,
    costs=None,
    base=1200.0,
    eager_base=1000.0,
    steps=None,
    setup=None,
    tests=None,
    rc=None,
    drop=(),
    args=None,
    cfg=None,
):
    """A session out directory; costs override COSTS per condition (None
    drops the condition), steps maps a condition to (graph, eager)."""
    d.mkdir(parents=True, exist_ok=True)
    w = lambda n, o: (d / n).write_text(json.dumps(o))  # noqa: E731
    w(
        "setup.result.json",
        {"sha": SHA, "dirty": "", "rc_uv": 0, "rc_clone": 0, "rc_checkout": 0}
        | {"rc_sync": 0, "torch": "2.9.1", "triton": "3.5.1", "gpu": "Tesla T4"}
        | (setup or {}),
    )
    w(
        "tests.result.json",
        {"rc": 0, "ok": True, "last": "60 passed, 2 skipped in 40s", "failed": []}
        | (tests or {}),
    )
    for p in lg.PARTS:
        w(f"{p}.result.json", {"rc": (rc or {}).get(p, 0), "minutes": 10.0})
    c = {k: v for k, v in (COSTS | (costs or {})).items() if v is not None}
    g = _study(base, c, steps or (lambda _: (STEPS, 0)), True, 5, cfg)
    e = _study(eager_base, COSTS, lambda _: (0, 3 * 127), False, 3)
    for k, v in (args or {}).items():
        g["args"][k] = v
    w(lg.GRAPHS_JSON, g)
    w(lg.EAGER_JSON, e)
    for n in drop:
        (d / n).unlink()
    return d


def _sum(tmp_path, **kw):
    return lg.summarize(str(_write(tmp_path / "s", **kw)), REF)


def _hits(s):
    return {k: v["hit"] for k, v in s["items"].items()}


def test_a_session_as_predicted_hits_every_item(tmp_path):
    s = _sum(tmp_path)
    assert _hits(s) == {str(i): True for i in range(1, 8)}
    assert s["row"] == {"row": "missed", "mixed_k": 0.09, "hotswap_k": 0.11}
    assert s["items"]["1"]["replay"] == {c: 1.0 for c in lg.CONDITIONS}
    assert s["items"]["2"]["graphs_base_tok_s"] == 1200.0
    assert s["items"]["2"]["eager_base_tok_s"] == 1000.0
    assert s["items"]["5"] == {"hit": True, "mixed": 0.15, "mixed_k": 0.09}


@pytest.mark.parametrize(
    "item, kw, hit",
    [
        # item 3, mixed_k: 5% to 15%
        ("3", {"costs": {"mixed_k": 0.05}}, True),
        ("3", {"costs": {"mixed_k": 0.15, "mixed": 0.16}}, True),
        ("3", {"costs": {"mixed_k": 0.0499}}, False),
        ("3", {"costs": {"mixed_k": 0.1501, "mixed": 0.16}}, False),
        # item 4, hotswap_k: 5% to 18%
        ("4", {"costs": {"hotswap_k": 0.05}}, True),
        ("4", {"costs": {"hotswap_k": 0.18}}, True),
        ("4", {"costs": {"hotswap_k": 0.0499}}, False),
        ("4", {"costs": {"hotswap_k": 0.1801}}, False),
        # item 5, mixed: 8% to 25% (and above mixed_k)
        ("5", {"costs": {"mixed": 0.08, "mixed_k": 0.06}}, True),
        ("5", {"costs": {"mixed": 0.25}}, True),
        ("5", {"costs": {"mixed": 0.0799, "mixed_k": 0.06}}, False),
        ("5", {"costs": {"mixed": 0.2501}}, False),
        # item 6, idle: at least 4%
        ("6", {"costs": {"idle": 0.04}}, True),
        ("6", {"costs": {"idle": 0.0399}}, False),
        ("6", {"costs": {"idle": -0.01}}, False),
        # item 2, the graphed plain model: 900 to 2,000 tokens/s
        ("2", {"base": 900.0, "eager_base": 800.0}, True),
        ("2", {"base": 2000.0}, True),
        ("2", {"base": 899.9, "eager_base": 800.0}, False),
        ("2", {"base": 2000.1}, False),
    ],
)
def test_each_band_edge_is_inclusive(tmp_path, item, kw, hit):
    s = _sum(tmp_path, **kw)
    assert s["items"][item]["hit"] is hit
    assert s["items"]["1"]["hit"]


def test_item_5_needs_mixed_above_mixed_k(tmp_path):
    assert not _sum(tmp_path / "a", costs={"mixed": 0.10, "mixed_k": 0.10})["items"][
        "5"
    ]["hit"]
    s = _sum(tmp_path / "b", costs={"mixed": 0.10, "mixed_k": 0.11})
    assert not s["items"]["5"]["hit"] and s["items"]["3"]["hit"]


@pytest.mark.parametrize("eager_base", [1200.0, 1300.0])
def test_item_2_needs_the_graphed_base_above_the_eager_one(tmp_path, eager_base):
    assert not _sum(tmp_path, eager_base=eager_base)["items"]["2"]["hit"]


@pytest.mark.parametrize(
    "mk, hk, row",
    [
        (0.0499, 0.0499, "met"),
        (-0.01, 0.0, "met"),
        (0.05, 0.0, "missed"),
        (0.0, 0.05, "missed"),
        (0.0499, 0.0501, "missed"),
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


@pytest.mark.parametrize(
    "name",
    [
        "setup.result.json",
        "tests.result.json",
        "graphs.result.json",
        "eager.result.json",
        lg.GRAPHS_JSON,
        lg.EAGER_JSON,
    ],
)
def test_a_missing_file_is_not_called_and_does_not_raise(tmp_path, name):
    # the kernel arms under 5%: a valid session would be met
    _not_called(_sum(tmp_path, costs={"mixed_k": 0.01, "hotswap_k": 0.01}, drop=[name]))


def test_an_empty_or_broken_directory_is_not_called(tmp_path):
    (tmp_path / "e").mkdir()
    _not_called(lg.summarize(str(tmp_path / "e"), REF))
    _not_called(lg.summarize(str(tmp_path / "nowhere"), REF))
    d = _write(tmp_path / "b")
    (d / lg.GRAPHS_JSON).write_text('{"conditions": {"base": [1, 2]')
    _not_called(lg.summarize(str(d), REF))
    (d / lg.GRAPHS_JSON).write_text('{"conditions": [], "args": 3, "env": null}')
    _not_called(lg.summarize(str(d), REF))
    (d / lg.GRAPHS_JSON).write_text('{"conditions": {"base": {"mean": "x"}}}')
    _not_called(lg.summarize(str(d), REF))


@pytest.mark.parametrize(
    "kw",
    [
        {"setup": {"dirty": " M server/lora.py"}},
        {"setup": {"dirty": None}},
        {"setup": {"sha": "f" * 40}},
        {"setup": {"sha": None}},
        {"setup": {"rc_sync": 1}},
        {"setup": {"rc_checkout": 1}},
        {"tests": {"ok": False}},
        {"tests": {"rc": 1}},
        {"rc": {"graphs": 1}},
        {"rc": {"eager": 124}},
        {"rc": {"graphs": None}},
        # not the session as written
        {"args": {"runs": 3}},
        {"args": {"graphs": False}},
        {"args": {"batch": 16}},
        {"cfg": {"block_k": 128, "block_n": 256, "n_split": 0, "num_warps": 4}},
        {"cfg": None},
        {"costs": {"hotswap_k": None}},
    ],
)
def test_a_session_not_as_written_is_not_called(tmp_path, kw):
    kw = {"costs": {"mixed_k": 0.01, "hotswap_k": 0.01}} | kw
    if kw.get("cfg", 0) is None:
        kw["cfg"] = {}
    _not_called(_sum(tmp_path, **kw))


def test_the_ref_must_prefix_the_setup_sha(tmp_path):
    d = str(_write(tmp_path / "s"))
    assert lg.summarize(d, REF)["items"]["1"]["hit"]
    assert lg.summarize(d, SHA)["items"]["1"]["hit"]
    for ref in ("", "0123456789ac", SHA + "0"):
        assert not lg.summarize(d, ref)["items"]["1"]["checks"]["sha"], ref


@pytest.mark.parametrize(
    "steps, hit",
    [
        ((95, 5), True),
        ((94, 6), False),
        ((0, 635), False),
        ((0, 0), False),
        ((None, 0), False),
    ],
)
def test_each_condition_needs_95_pct_of_its_steps_replayed(tmp_path, steps, hit):
    # one condition off; the others replay every step
    s = _sum(
        tmp_path,
        costs={"mixed_k": 0.01, "hotswap_k": 0.01},
        steps=lambda c: steps if c == "hotswap_k" else (STEPS, 0),
    )
    assert s["items"]["1"]["hit"] is hit
    assert s["items"]["1"]["checks"]["replay"] is hit
    assert s["row"]["row"] == ("met" if hit else "not called")
    if steps == (95, 5):
        assert s["items"]["1"]["replay"]["hotswap_k"] == pytest.approx(0.95)


def test_items_2_to_6_are_scored_whatever_item_1(tmp_path):
    s = _sum(tmp_path, setup={"dirty": "?? x"})
    assert _hits(s) == {"1": False, "7": False} | {str(i): True for i in range(2, 7)}


def test_the_cli_writes_the_summary(tmp_path, capsys):
    d = _write(tmp_path / "s")
    out = tmp_path / "summary.json"
    assert lg.main([str(d), "--ref", REF, "--out", str(out)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == {"items": {str(i): True for i in range(1, 8)}, "row": "missed"}
    assert json.loads(out.read_text())["row"]["row"] == "missed"


# --- the doc ------------------------------------------------------------


def _doc() -> str:
    raw = DOC.read_bytes()
    return raw[:PREDICTION_BYTES].decode()


def test_the_docs_table_has_the_scorers_items():
    rows = re.findall(r"^\| (\d) +\| (.*?) +\|$", _doc(), re.M)
    assert [n for n, _ in rows] == [str(i) for i in range(1, 8)]
    s = lg.summarize(str(ROOT / "nowhere"), REF)
    assert list(s["items"]) == [n for n, _ in rows]


def test_the_doc_states_the_scorers_bands():
    rows = dict(re.findall(r"^\| (\d) +\| (.*?) +\|$", _doc(), re.M))
    pct = lambda b: f"{100 * b[0]:.0f}% to {100 * b[1]:.0f}%"  # noqa: E731
    assert f"at least {100 * lg.MIN_REPLAY:.0f}% of the timed decode steps" in rows["1"]
    assert "900 to 2,000 tokens/s" in rows["2"] and lg.BASE_TOK_S == (900, 2000)
    assert "above the eager study's plain model" in rows["2"]
    assert "(mixed_k): " + pct(lg.MIXED_K) in rows["3"]
    assert "(hotswap_k): " + pct(lg.HOTSWAP_K) in rows["4"]
    assert "(mixed): " + pct(lg.MIXED) + ", and more than mixed_k" in rows["5"]
    assert f"(idle): at least {100 * lg.IDLE_MIN:.0f}%" in rows["6"]
    assert rows["7"] == "the row: missed"
    flat = " ".join(_doc().split())
    assert f"mixed_k and hotswap_k costs are both under {100 * lg.TARGET:.1f}%" in flat
    assert f"either is {100 * lg.TARGET:.1f}% or more" in flat
    assert "**not called**: item 1 fails" in flat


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


def test_the_script_runs_the_docs_commands():
    k = _consts()
    flat = " ".join(_doc().split())
    lines = SCRIPT.read_text().splitlines()
    assert 'SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")' in lines
    # step 3 as the doc writes it, then the model and the label
    doc_cmd = re.search(r"`bench\.lora_study (--device cuda --graphs [^`]*)`", flat)
    assert doc_cmd.group(1) == "--device cuda --graphs --kernel-ab --batch 32 --runs 5"
    assert k["GRAPHS_ARGS"] == (
        "--device cuda --model Qwen/Qwen2.5-1.5B-Instruct --graphs --kernel-ab "
        "--batch 32 --runs 5 --label t4_graphs"
    )
    assert "`Qwen/Qwen2.5-1.5B-Instruct`" in flat
    # step 4: the same without --graphs, three runs
    assert "the same study without `--graphs`, three runs per condition" in flat
    assert k["EAGER_ARGS"] == (
        k["GRAPHS_ARGS"]
        .replace(" --graphs", "")
        .replace("--runs 5", "--runs 3")
        .replace("t4_graphs", "t4_eager")
    )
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
    assert k["CAPS_S"] == {"tests": 600, "graphs": 1500, "eager": 900}


def test_the_script_sets_the_docs_kernel_config():
    k = _consts()
    flat = " ".join(_doc().split())
    m = re.search(
        r"\(`block_k (\d+), block_n (\d+), n_split (\d+), num_warps (\d+)`\)", flat
    )
    doc_cfg = dict(zip(("block_k", "block_n", "n_split", "num_warps"), m.groups()))
    assert k["KERNEL_CFG"] == {n: int(v) for n, v in doc_cfg.items()} == lg.KERNEL_CFG
    src = SCRIPT.read_text()
    assert 'env={"NANOSERVE_LORA_KERNEL_CFG": json.dumps(KERNEL_CFG)}' in src
    from server.kernels import lora_delta

    old = lora_delta.os.environ.get("NANOSERVE_LORA_KERNEL_CFG")
    try:
        lora_delta.os.environ["NANOSERVE_LORA_KERNEL_CFG"] = json.dumps(k["KERNEL_CFG"])
        assert lora_delta.cfg_from_env() == lg.KERNEL_CFG
    finally:
        if old is None:
            lora_delta.os.environ.pop("NANOSERVE_LORA_KERNEL_CFG")
        else:
            lora_delta.os.environ["NANOSERVE_LORA_KERNEL_CFG"] = old


def test_the_studies_parse_and_write_where_the_scorer_reads():
    from bench import lora_study as ls

    k = _consts()
    assert (k["GRAPHS_JSON"], k["EAGER_JSON"]) == (lg.GRAPHS_JSON, lg.EAGER_JSON)
    for name, args in (("graphs", k["GRAPHS_ARGS"]), ("eager", k["EAGER_ARGS"])):
        a = ls.parse_args([*args.split(), "--out", "/x/y.json"])
        assert {f: getattr(a, f) for f in lg.ARGS[name]} == lg.ARGS[name]
        assert a.model == "Qwen/Qwen2.5-1.5B-Instruct" and a.out == "/x/y.json"
    src = SCRIPT.read_text()
    # --out is the result file's full path, in OUT
    assert "-m bench.lora_study {args} --out {OUT}/{out_json}" in src
    assert 'study("graphs", GRAPHS_ARGS, GRAPHS_JSON)' in src
    assert 'study("eager", EAGER_ARGS, EAGER_JSON)' in src
    for key in lg.SETUP_RCS:
        assert f'"{key}"' in src, key


def _script():
    spec = importlib.util.spec_from_file_location("kaggle_lora_graphs", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # main() is behind __name__ == "__main__"
    return mod


def test_the_scripts_sh_keeps_the_commands_rc(tmp_path):
    k = _script()
    log = tmp_path / "x.log"
    assert k.sh("echo hi; exit 3", 30, cwd=str(tmp_path), log=str(log)) == 3
    assert log.read_text() == "hi\n"
    assert k.sh("false | cat", 30, cwd=str(tmp_path), log=str(log)) == 1
    assert k.sh("true", 30, cwd=str(tmp_path), log=str(log)) == 0
    assert k.sh("sleep 5", 0.5, cwd=str(tmp_path)) == 124


def test_the_scripts_table_carries_the_decode_steps():
    k = _script()
    d = _study(1200.0, COSTS, lambda _: (600, 35), True, 5)
    rows = k.study_rows(d)
    assert list(rows) == list(COSTS)
    cols = k.STUDY_COLS.split(",")
    r = dict(zip(cols, rows["mixed_k"]))
    assert r["graph_steps"] == 600 and r["eager_steps"] == 35
    assert r["cost_pct"] == 9.0 and r["mean"] == pytest.approx(1092.0)
    assert k.study_rows({"missing": "x"}) == {}


def test_the_script_refuses_a_sha_that_is_not_40_hex(monkeypatch):
    k = _script()
    assert k.SHA == "__SHA__" or re.fullmatch(r"[0-9a-f]{40}", k.SHA)
    monkeypatch.setattr(k, "SHA", "__SHA__")
    monkeypatch.setattr(k.os, "makedirs", lambda *a, **kw: pytest.fail("ran"))
    with pytest.raises(SystemExit, match="40-hex"):
        k.main()


# --- 2026-12-16: the outcome -------------------------------------------------

RES = ROOT / "results" / "lora_graphs_t4"
PUSHED = "87ab77ba75de6676ae74f8f6a559c915d892be32"


def _session_study(name):
    return json.loads((RES / "session" / f"lora_study_t4_{name}.json").read_text())


def test_the_pushed_prediction_is_a_prefix():
    pushed = subprocess.run(
        ["git", "show", f"{PUSHED}:docs/lora_graphs_t4.md"],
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
    got = json.loads(json.dumps(lg.summarize(str(RES / "session"), PUSHED[:12])))
    assert got == json.loads((RES / "summary.json").read_text())
    hits = {k: v["hit"] for k, v in got["items"].items()}
    assert hits == {
        "1": True,
        "2": True,
        "3": True,
        "4": True,
        "5": False,
        "6": True,
        "7": True,
    }
    assert got["row"]["row"] == "missed"


def test_the_outcome_states_what_the_files_show():
    raw = DOC.read_text()
    d = " ".join(raw[raw.index("## 2026-12-16: the outcome") :].split())
    g, e = _session_study("graphs")["conditions"], _session_study("eager")["conditions"]

    def pct(c, k):
        return f"{100 * c[k]['cost_vs_base']:.1f}%"

    assert "Six of seven." in d
    assert (
        f"cost {pct(g, 'mixed_k')} through the delta kernel ({g['mixed_k']['mean']:,.1f}"
        in d
    )
    assert f"{g['mixed_k']['min']:,.1f} to {g['mixed_k']['max']:,.1f}" in d
    assert (
        f"against {g['base']['mean']:,.1f}, {g['base']['min']:,.1f} to {g['base']['max']:,.1f}"
        in d
    )
    assert (
        f"{pct(g, 'hotswap_k')} while hot-swapping ({g['hotswap_k']['mean']:,.1f})" in d
    )
    assert (
        f"they cost {pct(e, 'mixed_k')} and {pct(e, 'hotswap_k')} through the kernel"
        in d
    )
    assert f"{pct(e, 'mixed')} and {pct(e, 'hotswap')} through the two matmuls" in d
    assert f"against a plain model at {e['base']['mean']:.1f}" in d
    assert f"serves {g['mixed_k']['mean'] / e['base']['mean']:.2f} times" in d
    assert f"costs {pct(g, 'mixed')} ({g['mixed']['mean']:.1f}" in d
    assert f"is {100 * g['mixed_k']['vs_matmul']['change']:.1f}% faster here" in d
    assert f"({100 * g['hotswap_k']['vs_matmul']['change']:.1f}% hot-swapping)" in d
    # eager, the kernel and the two matmuls are within noise with every row
    # on a different adapter, not while hot-swapping
    assert e["mixed_k"]["vs_matmul"]["within_noise"]
    assert not e["hotswap_k"]["vs_matmul"]["within_noise"]
    assert f"different adapter ({100 * e['mixed_k']['vs_matmul']['change']:.1f}%)" in d
    hk, hm = e["hotswap_k"], e["hotswap"]
    assert (
        f"kernel is {100 * hk['vs_matmul']['change']:.1f}% faster there, outside noise "
        f"({hk['mean']:.1f}, {hk['min']:.1f} to {hk['max']:.1f}, against "
        f"{hm['mean']:.1f}, {hm['min']:.1f} to {hm['max']:.1f})"
    ) in d
    # the row misses on both kernel arms, by these margins
    over = [100 * g[k]["cost_vs_base"] - 5 for k in ("mixed_k", "hotswap_k")]
    assert round(over[0], 1) == 0.5 and "half a point over 5%" in d
    assert f"{over[1]:.1f} points over while hot-swapping" in d
    assert f"Idle costs {pct(g, 'idle')}" in d
    # every timed decode step replayed, in every graphed condition
    n = {c: r["decode_steps"] for c, r in g.items()}
    assert all(s["eager"] == 0 and s["graph"] == 635 for s in n.values())
    assert "635 of 635 in each condition" in d
    # the clocks, per run, from the study's own samples
    gates = _session_study("graphs")["env"]["row_gates"]
    mhz = {}
    for x in gates:
        mhz.setdefault(x["cond"], []).append(x["gpu_during"]["sm_mhz_mean"])
    k = mhz["mixed_k"] + mhz["hotswap_k"]
    assert f"(mean {min(k):,.0f} to {max(k):,.0f} MHz per run)" in d
    assert f"plain model ({min(mhz['base']):,.0f} to {max(mhz['base']):,.0f})" in d
    mm = mhz["idle"] + mhz["mixed"] + mhz["hotswap"]
    assert (
        min(mm) >= min(mhz["base"]) - 5
        and f"({min(mm):,.0f} to {max(mm):,.0f} MHz per run)" in d
    )
    pw = [x["gpu_during"]["power_w_mean"] for x in gates]
    assert f"a mean of {min(pw):.0f} to {max(pw):.0f} W per run" in d
    share = [x["gpu_during"]["throttle_share"] for x in gates]
    assert f"{100 * min(share):.0f}% to {100 * max(share):.0f}% of each run" in d
    assert all("sw_power_cap" in x["gpu_during"]["throttle_seen"] for x in gates)
    em = [
        x["gpu_during"]["sm_mhz_mean"]
        for x in _session_study("eager")["env"]["row_gates"]
    ]
    assert f"ran at {min(em):,.0f} to {max(em):,.0f} MHz" in d
    assert f"{_session_study('graphs')['swaps_per_run']} swaps a run" in d
