"""The two-L4 prediction for tensor parallel with CUDA graphs
(docs/tp_graph.md), its scorer (bench/tp_graph_summary.py) on synthetic
session directories, its wrapper (scripts/l4_tp_graph.py) and the
repro_t4 part the wrapper pins."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import time

import pytest

from bench import tp_graph_summary as tg

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "tp_graph.md"
REF = "0328ffed42ea"  # the part's commit, the wrapper's pin
SHA = REF + "0" * 28
ONE = 500.0  # one GPU, tokens/s
L4 = "GPU {i}: NVIDIA L4 (UUID: GPU-{i}aaaaaaa-0000-0000-0000-000000000000)"
T4 = "GPU {i}: Tesla T4 (UUID: GPU-{i}aaaaaaa-0000-0000-0000-000000000000)"


def _runs(mean, n=3, errors=0, requests=None, tokens=None):
    requests = tg.REQUESTS if requests is None else requests
    tokens = requests * tg.MAX_TOKENS if tokens is None else tokens
    return [
        {
            "tokens_per_s": mean * (1 + d),
            "ttft_p50_ms": 300.0,
            "tpot_p50_ms": 40.0,
            "errors": errors,
            "requests": requests,
            "completion_tokens": tokens,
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


def _write(
    d: pathlib.Path,
    ratio=lambda o: 1.55,
    setup=None,
    steps=None,
    gpus=(L4.format(i=0), L4.format(i=1)),
    runs=None,
    logs=None,
):
    """A session directory: the two-GPU arm at ratio(order) times the
    one-GPU arm, at concurrency 32 (and a concurrency-8 cell the scorer
    must ignore)."""
    d.mkdir(parents=True, exist_ok=True)
    w = lambda n, o: (d / n).write_text(json.dumps(o))  # noqa: E731
    w(
        "setup.result.json",
        {"sha": SHA, "dirty": "", "rc_checkout": 0, "rc_sync": 0, "rc_vllm": 0}
        | (setup or {}),
    )
    for n in tg.STEPS:
        w(f"{n}.result.json", {"rc": (steps or {}).get(n, 0)})
    (d / "tpg_topo.log").write_text("\n".join(gpus) + "\ntopo_rc=255\n8\n")
    for o in tg.ORDERS:
        r = (runs or {}).get(o, {})
        arms = [
            {"server": tg.ONE, "concurrency": 32, "runs": _runs(ONE, **r.get("one", {}))},
            {"server": tg.TP, "concurrency": 32, "runs": _runs(ONE * ratio(o), **r.get("tp", {}))},
            {"server": tg.TP, "concurrency": 8, "runs": _runs(1.0, n=1)},
        ]  # fmt: skip
        if o == "tp_first":
            arms = [arms[1], arms[0], arms[2]]
        w(f"tpg_{o}.json", {"cells": arms})
        ld = d / "logs" / f"tpg_{o}"
        ld.mkdir(parents=True, exist_ok=True)
        for name, text in {
            "nanoserve_default_c32.log": "ready\nbye.\n",
            "nanoserve_default_tp_c32.log": "ready\nbye.\n",
            **(logs or {}).get(o, {}),
        }.items():
            (ld / name).write_text(text)
    return d


def _sum(tmp_path, **kw):
    return tg.summarize(str(_write(tmp_path / "s", **kw)), REF)


def _hits(res):
    return {k: v["hit"] for k, v in res["items"].items()}


def test_a_clean_session_inside_the_band_hits_every_item(tmp_path):
    res = _sum(tmp_path)
    assert _hits(res) == {"1": True, "2": True, "3": True, "4": True}
    assert res["row"] == {"row": "missed", "got": [pytest.approx(1.55)] * 2}
    o = res["session"]["orders"]["one_first"]
    assert o["one"]["runs"] == 3 and o["one"]["mean"] == pytest.approx(ONE)
    assert o["apart"] is True
    assert o["one"]["gpu0_mhz_loaded"] == pytest.approx(2000.0)


def test_the_row_is_met_only_at_1_70_in_each_order(tmp_path):
    met = _sum(tmp_path / "a", ratio=lambda o: 1.70)
    assert met["row"]["row"] == "met" and _hits(met)["4"] is False
    assert _hits(met)["3"] is True  # the band's top is the target
    one = _sum(tmp_path / "b", ratio=lambda o: 1.72 if o == "one_first" else 1.69)
    assert one["row"]["row"] == "missed"


@pytest.mark.parametrize(
    "ratio,hit",
    [(1.30, True), (1.70, True), (1.299, False), (1.701, False)],
)
def test_item_3_band_in_each_order(tmp_path, ratio, hit):
    both = _sum(tmp_path / "a", ratio=lambda o: ratio)
    assert _hits(both)["3"] is hit
    one = _sum(tmp_path / "b", ratio=lambda o: ratio if o == "tp_first" else 1.5)
    assert _hits(one)["3"] is hit


@pytest.mark.parametrize(
    "kw",
    [
        {"setup": {"sha": "f" * 40}},
        {"setup": {"dirty": " M server/engine.py"}},
        {"setup": {"rc_vllm": 1}},
        {"steps": {"tpg_tp_first": 124}},
        {"steps": {"tpg_topo": None}},
        {"gpus": (T4.format(i=0), T4.format(i=1))},
        {"gpus": (L4.format(i=0),)},
        {"runs": {"one_first": {"tp": {"n": 2}}}},
        {"runs": {"tp_first": {"one": {"errors": 1}}}},
        {"runs": {"tp_first": {"tp": {"tokens": 64 * 127}}}},
        {"runs": {"one_first": {"one": {"requests": 32}}}},
    ],
)
def test_anything_off_the_run_as_written_voids_it(tmp_path, kw):
    res = _sum(tmp_path, **kw)
    assert _hits(res)["1"] is False
    assert res["row"]["row"] == "void" and _hits(res)["4"] is False


def test_a_missing_arm_voids_it(tmp_path):
    d = _write(tmp_path / "s")
    (d / "tpg_tp_first.json").write_text(json.dumps({"cells": []}))
    res = tg.summarize(str(d), REF)
    assert _hits(res)["1"] is False and res["row"]["row"] == "void"


def test_a_watchdog_in_any_server_log_misses_item_2(tmp_path):
    dump = "Fatal Python error: Aborted\n\nThread 0x1 (most recent call first):\n"
    res = _sum(tmp_path, logs={"tp_first": {"nanoserve_default_tp_c32.log": dump}})
    assert _hits(res)["2"] is False
    assert res["items"]["2"]["got"] == ["tpg_tp_first/nanoserve_default_tp_c32.log"]
    assert _hits(res)["1"] is True


def test_the_scorer_reads_the_servers_bench_compare_names():
    from bench import compare

    a = argparse.Namespace(
        workload="short",
        max_tokens=128,
        spec_engine="spec_cont",
        engine="paged_fused_graph_compiled",
        model="m",
        nanoserve_port=1,
        device="cuda",
        dtype=None,
        quant=None,
        tp=2,
    )
    one = compare.nanoserve_spec(a, 32, prefill_first=True, skip_idle=True)
    tp = compare.nanoserve_spec(a, 32, prefill_first=True, skip_idle=True, tp=2)
    assert (one.name, tp.name) == (tg.ONE, tg.TP)
    assert tp.env["NANOSERVE_PREFILL_FIRST"] == "1"
    assert tp.env["NANOSERVE_SKIP_IDLE_STEP"] == "1"
    # neither arm sets the fused-attention variable itself: both take
    # NANOSERVE_FUSED_ATTN=3 from the part's environment
    assert "NANOSERVE_FUSED_ATTN" not in one.env | tp.env
    assert "--tp" in tp.cmd and "--tp" not in one.cmd
    assert "nanoserve_default_tp" in compare.SERVERS


def test_the_part_runs_both_orders_at_32_with_the_tensor_core_kernel(monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import repro_t4

    seen = []
    monkeypatch.setattr(
        repro_t4, "profile", lambda name, *a, **k: seen.append(name) or 0
    )
    monkeypatch.setattr(
        repro_t4,
        "compare",
        lambda name, servers, engine, extra, env=None: (
            seen.append((name, servers, engine, extra, env)) or 0
        ),
    )
    rc = repro_t4.tp_graph_l4()
    assert rc == {"tpg_topo": 0, "tpg_one_first": 0, "tpg_tp_first": 0}
    assert list(rc) == list(tg.STEPS)
    env = {"NANOSERVE_GRAPH_PREFILL": "1", "NANOSERVE_FUSED_ATTN": "3"}
    extra = "--workload short --concurrency 32 --runs 3 --tp 2"
    assert seen == [
        "tpg_topo",
        ("tpg_one_first", "nanoserve_default nanoserve_default_tp",
         "paged_fused_graph_compiled", extra, env),
        ("tpg_tp_first", "nanoserve_default_tp nanoserve_default",
         "paged_fused_graph_compiled", extra, env),
    ]  # fmt: skip


def test_the_wrapper_stops_at_its_deadline(monkeypatch):
    from scripts import l4_tp_graph as w

    monkeypatch.setattr(w, "DEADLINE_S", 2)
    monkeypatch.setattr(w, "T0", time.time())
    t = time.time()
    assert w.run([sys.executable, "-c", "import time; time.sleep(60)"], cwd=".") == 124
    assert time.time() - t < 20
    assert w.run([sys.executable, "-c", "pass"], cwd=".") == 124  # past it
    monkeypatch.setattr(w, "T0", time.time())
    assert w.run([sys.executable, "-c", "raise SystemExit(3)"], cwd=".") == 3


def test_the_deadline_caps_the_cost():
    from scripts import l4_tp_graph as w

    # about $2.5 an hour for the container (12-16: $1.78 for 43.3 minutes)
    rate = 1.78 / 43.3 * 60
    assert w.DEADLINE_S == 38 * 60
    assert 3.32 + rate * w.DEADLINE_S / 3600 < 5.0
    assert w.ENV["NANOSERVE_COMPARE_CAP_S"] == "900"


def test_the_doc_quotes_the_scorer():
    doc = " ".join(DOC.read_text().split())
    lo, hi = tg.PRED_TP_OVER_ONE
    assert (
        f"| 3 | two GPUs over one, tokens/s at concurrency 32: {lo:.2f} to {hi:.2f}, in each order |"
        in doc
    )
    assert "| 4 | the 1.7x row is missed |" in doc
    assert f"at least {tg.TARGET:.2f} times" in doc
    assert "38 minutes after it starts" in doc and "$1.68 is left" in doc
    rows = re.findall(r"^\| (\d) +\|", DOC.read_text(), re.M)
    assert rows == ["1", "2", "3", "4"]  # fmt: skip


def test_the_wrapper_pins_the_part():
    from scripts import l4_tp_graph as w

    assert w.REF == REF and w.PARTS == "tp_graph_l4"
    assert w.MODEL == "Qwen/Qwen2.5-7B-Instruct"
    assert f"`{REF}`" in DOC.read_text()

    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)

    if git("cat-file", "-e", REF).returncode:
        pytest.skip("shallow checkout")
    assert git("merge-base", "--is-ancestor", REF, "HEAD").returncode == 0
    assert "def tp_graph_l4()" in git("show", f"{REF}:scripts/repro_t4.py").stdout
    # nothing the session runs has changed since the pin
    ran = (
        "scripts/repro_t4.py",
        "bench/compare.py",
        "bench/repro_summary.py",
        "server",
        "serve.py",
    )
    changed = git("diff", "--name-only", REF, "HEAD", "--", *ran).stdout.split()
    assert changed == []


# the prediction as pushed before the session; an outcome or addendum goes
# after these bytes, never inside them
PREDICTION_BYTES = 9158
PREDICTION_SHA256 = "80dcfd2cd4a4905ef8007ce76740c4c0e46f9b23a1e544018e89544c095bb94e"


def test_the_prediction_is_frozen():
    import hashlib

    raw = DOC.read_bytes()
    assert len(raw) >= PREDICTION_BYTES
    assert hashlib.sha256(raw[:PREDICTION_BYTES]).hexdigest() == PREDICTION_SHA256
