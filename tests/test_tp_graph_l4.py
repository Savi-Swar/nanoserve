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


DUMP = "Fatal Python error: Aborted\n\nThread 0x1 (most recent call first):\n"


@pytest.mark.parametrize("order", ["one_first", "tp_first"])
@pytest.mark.parametrize(
    "log", ["nanoserve_default_c32.log", "nanoserve_default_tp_c32.log"]
)
def test_a_watchdog_in_any_server_log_misses_item_2(tmp_path, order, log):
    res = _sum(tmp_path, logs={order: {log: DUMP}})
    assert _hits(res)["2"] is False
    assert res["items"]["2"]["got"] == {
        "watchdog": [f"tpg_{order}/{log}"],
        "missing": [],
    }
    assert _hits(res)["1"] is True


@pytest.mark.parametrize(
    "gone",
    [
        "logs",
        "logs/tpg_one_first",
        "logs/tpg_tp_first/nanoserve_default_tp_c32.log",
        "logs/tpg_one_first/nanoserve_default_c32.log",
    ],
)
def test_item_2_needs_every_server_log(tmp_path, gone):
    import shutil

    d = _write(tmp_path / "s")
    p = d / gone
    shutil.rmtree(p) if p.is_dir() else p.unlink()
    res = tg.summarize(str(d), REF)
    assert _hits(res)["2"] is False and res["items"]["2"]["got"]["missing"]
    assert res["items"]["2"]["got"]["watchdog"] == []


@pytest.mark.parametrize(
    "name", ["NVIDIA L40S", "NVIDIA L4S", "NVIDIA L40", "NVIDIA A10G"]
)
def test_only_an_l4_is_an_l4(tmp_path, name):
    g = tuple(L4.format(i=i).replace("NVIDIA L4", name) for i in range(2))
    res = _sum(tmp_path, gpus=g)
    assert _hits(res)["1"] is False and res["row"]["row"] == "void"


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
    # the full gather the part measured; the local argmax is the default since
    env = {
        "NANOSERVE_GRAPH_PREFILL": "1",
        "NANOSERVE_FUSED_ATTN": "3",
        "NANOSERVE_TP_LOCAL_ARGMAX": "0",
    }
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


def _fake_proc(root, envs):
    for pid, env in envs.items():
        d = root / str(pid)
        d.mkdir(parents=True)
        if env is not None:
            (d / "environ").write_bytes(b"\0".join(x.encode() for x in env) + b"\0")
    (root / "self").mkdir()
    return root


def test_tagged_finds_every_process_with_the_tag(tmp_path):
    import os

    from scripts import l4_tp_graph as w

    tag = f"TPG_RUN_TAG={w.TAG}"
    root = _fake_proc(
        tmp_path / "proc",
        {
            11: ["PATH=/bin", tag],
            12: [tag, "HOME=/root"],
            13: ["PATH=/bin", f"TPG_RUN_TAG={w.TAG}x"],  # another tag
            14: ["PATH=/bin"],
            15: None,  # gone or unreadable
            os.getpid(): [tag],  # the wrapper itself
        },
    )
    assert sorted(w.tagged(str(root))) == [11, 12]
    assert w.tagged(str(tmp_path / "none")) == []


@pytest.mark.skipif(not pathlib.Path("/proc/self/environ").exists(), reason="Linux")
def test_the_deadline_reaches_a_grandchild_in_its_own_session(monkeypatch, tmp_path):
    import os

    from scripts import l4_tp_graph as w

    pidfile = tmp_path / "pid"
    child = (
        "import subprocess, sys, time\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'],"
        " start_new_session=True)\n"
        f"open({str(pidfile)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(120)\n"
    )
    monkeypatch.setattr(w, "DEADLINE_S", 4)
    monkeypatch.setattr(w, "T0", time.time())
    assert w.run([sys.executable, "-c", child], cwd=".") == 124
    pid = int(pidfile.read_text())
    try:
        os.kill(pid, 0)
        with open(f"/proc/{pid}/stat") as f:
            state = f.read().split()[2]
        assert state == "Z", f"grandchild {pid} still alive ({state})"
    except ProcessLookupError:
        pass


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
    rows = re.findall(
        r"^\| (\d) +\|", DOC.read_bytes()[:PREDICTION_BYTES].decode(), re.M
    )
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
    # nothing the session runs has changed since the pin,
    ran = (
        "scripts/repro_t4.py",
        "bench/compare.py",
        "bench/repro_summary.py",
        "server",
        "serve.py",
    )
    # beyond the later changes listed with their blobs (the same registry
    # the other pins read)
    from tests.test_gprefill_default import listed_violations

    changed = git("diff", "--name-only", REF, "HEAD", "--", *ran).stdout.split()

    def blob(f):
        return git("rev-parse", f"HEAD:{f}").stdout.strip()

    assert listed_violations(changed, blob) == []


# the prediction as pushed before the session; an outcome or addendum goes
# after these bytes, never inside them
PREDICTION_BYTES = 9158
PREDICTION_SHA256 = "80dcfd2cd4a4905ef8007ce76740c4c0e46f9b23a1e544018e89544c095bb94e"


def test_the_prediction_is_frozen():
    import hashlib

    raw = DOC.read_bytes()
    assert len(raw) >= PREDICTION_BYTES
    assert hashlib.sha256(raw[:PREDICTION_BYTES]).hexdigest() == PREDICTION_SHA256


# --- the outcome (docs/tp_graph.md, 2026-12-20) -----------------------------

RES = ROOT / "results" / "tp_graph_l4"


def test_the_committed_summary_is_the_scorer_on_the_committed_session():
    got = tg.summarize(str(RES / "session"), REF)
    want = json.loads((RES / "summary.json").read_text())
    assert json.loads(json.dumps(got)) == want
    assert {k: v["hit"] for k, v in want["items"].items()} == dict.fromkeys(
        "1234", True
    )
    assert want["row"]["row"] == "missed"
    assert want["session"]["setup"]["sha"].startswith(REF)


def test_the_outcome_quotes_the_summary():
    s = json.loads((RES / "summary.json").read_text())["session"]
    o = {k: s["orders"][k] for k in tg.ORDERS}
    raw = DOC.read_bytes()
    out = " ".join(raw[PREDICTION_BYTES:].decode().split())
    assert out.startswith("## 2026-12-20: the outcome")
    f = lambda v, n=1: f"{v:.{n}f}"  # noqa: E731
    r = [f(o[k]["tp_over_one"], 3) for k in tg.ORDERS]
    assert f"| 3 | two over one, c32: 1.30 to 1.70 | {r[0]} | {r[1]} | yes |" in out
    tp = [f(o[k]["tp"]["mean"]) for k in tg.ORDERS]
    one = [f(o[k]["one"]["mean"]) for k in tg.ORDERS]
    assert f"two L4s serve {tp[0]} and {tp[1]} tokens/s" in out
    assert f"against {one[0]} and {one[1]} for one L4" in out
    assert f"{r[0]} and {r[1]} times, not 1.70" in out
    tpot1 = [f(o[k]["one"]["tpot_p50_ms"]) for k in tg.ORDERS]
    tpot2 = [f(o[k]["tp"]["tpot_p50_ms"]) for k in tg.ORDERS]
    assert (
        f"falls from {tpot1[0]} and {tpot1[1]} ms on one L4 to {tpot2[0]} and {tpot2[1]} on two"
        in out
    )
    rest = [
        f(o[k]["tp"]["tpot_p50_ms"] - 0.54 * o[k]["one"]["tpot_p50_ms"])
        for k in tg.ORDERS
    ]
    assert f"does not split is {rest[0]} and {rest[1]} ms" in out
    ttft = [f(o[k][a]["ttft_p50_ms"]) for a in ("one", "tp") for k in tg.ORDERS]
    assert (
        f"{ttft[0]} and {ttft[1]} ms on one L4, {ttft[2]} and {ttft[3]} on two" in out
    )
    mhz = [
        f"{o[k][a]['gpu0_mhz_loaded']:,.0f}" for a in ("one", "tp") for k in tg.ORDERS
    ]
    assert f"{mhz[0]} and {mhz[1]} MHz on one L4, {mhz[2]} and {mhz[3]} on" in out
    assert all(o[k]["apart"] for k in tg.ORDERS)


def test_the_outcome_pins_its_other_figures():
    raw = DOC.read_bytes()
    out = " ".join(raw[PREDICTION_BYTES:].decode().split())
    s = json.loads((RES / "summary.json").read_text())["session"]["orders"]
    sess = RES / "session"
    # output agreement, from each order's compare table
    agree = set()
    for order in tg.ORDERS:
        md = (sess / f"tpg_{order}.md").read_text()
        agree |= set(
            re.findall(r"^Output agreement, concurrency 32 .* (\d+/\d+)\.$", md, re.M)
        )
    assert len(agree) == 1
    a, n = agree.pop().split("/")
    assert f"{a} of {n} prompts gave identical text on both arms in each order" in out
    # beside 12-16's eager tensor-parallel session, paired by order
    old = json.loads((ROOT / "results" / "tp_l4" / "summary.json").read_text())
    old = old["session"]["cells"]["32"]
    r = sorted(s[k]["tp"]["mean"] / old[k]["tp"]["mean"] for k in tg.ORDERS)
    assert (
        f"about {r[0]:.2f} to {r[1]:.2f} times what two L4s served without graphs"
        in out
    )
    olds = [f"{old[k]['tp']['mean']:.1f}" for k in tg.ORDERS]
    assert f"({olds[0]} and {olds[1]})" in out
    # the session's own clocks
    setup = json.loads((sess / "setup.result.json").read_text())["minutes"]
    done = json.loads((sess / "done.result.json").read_text())["minutes"]
    assert f"setup {setup:.1f} minutes and the part {done:.1f}" in out
    # the two-GPU step 1.70 would need, from the one-GPU step
    one = [s[k]["one"]["tpot_p50_ms"] for k in tg.ORDERS]
    need = {f"{t / tg.TARGET:.1f}" for t in one}
    assert len(need) == 1
    assert f"be {need.pop()} ms, so that part would have to fall to about" in out
    # dashboard literals: credit before minus after, and the cap's running total
    assert "$10.39 of credit left before the spawn and $9.75 after" in out
    assert round(10.39 - 9.75, 2) == 0.64 and round(3.32 + 0.64, 2) == 3.96
    assert "about $0.64. TP work in total: about $3.96 of the $5 cap." in out
