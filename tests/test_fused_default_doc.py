"""docs/fused_default.md: the wrapper it names, the commit it pins, the
figures it quotes recomputed from the run files they come from, and its
bands held equal to the ones bench.fused_default_summary scores."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import pathlib
import re
import subprocess
import types

import pytest

from bench import fused_default_summary as fd

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "fused_default.md"


def _load(name: str = "t4_fused_default", mode: str | None = None, monkeypatch=None):
    if monkeypatch is not None:
        if mode is None:
            monkeypatch.delenv("NANOSERVE_FD_MODE", raising=False)
        else:
            monkeypatch.setenv("NANOSERVE_FD_MODE", mode)
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def flat(text: str | None = None) -> str:
    return " ".join((DOC.read_text() if text is None else text).split())


def prediction() -> str:
    """The pre-registered part: everything before the first dated section."""
    text = DOC.read_text()
    cut = text.find("\n## 2026-")
    return text if cut < 0 else text[:cut]


def addenda() -> str:
    text = DOC.read_text()
    cut = text.find("\n## 2026-")
    return "" if cut < 0 else text[cut:]


def test_the_pushed_prediction_is_a_byte_prefix_of_the_doc():
    """What was pushed at d232caa (2026-12-14 02:40:05Z), before any GPU
    run of this pull request, is still the head of the file."""
    raw = DOC.read_bytes()
    assert hashlib.sha256(raw[:PUSHED_BYTES]).hexdigest() == PUSHED_SHA256
    assert raw[PUSHED_BYTES:].startswith(b"\n## 2026-12-14: ")
    assert prediction().encode() == raw[:PUSHED_BYTES]


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)


def j(path: str):
    return json.loads((ROOT / path).read_text())


# the pre-registration as first pushed, and the commit it pinned then
PUSHED_BYTES = 11119
PUSHED_SHA256 = "6c0b703df6c3e23d768a7e82002a38cfc9483922c4a483b5406eb73f6389fe73"
FIRST_PIN = "45d4066e8696"
GATE_PR = "results/fused_default/gate_pr"


def full_history():
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")


# --- the wrapper and the pin ------------------------------------------------


@pytest.mark.parametrize(
    "mode, parts, stem",
    [
        (None, "cuda,fused_gate,short_fd", "t4_fused_default"),
        ("session", "cuda,fused_gate,short_fd", "t4_fused_default"),
        ("gate", "cuda,fused_gate", "t4_fused_gate"),
    ],
)
def test_wrapper_runs_setup_then_the_parts(monkeypatch, tmp_path, mode, parts, stem):
    w = _load(mode=mode, monkeypatch=monkeypatch)
    assert w.PARTS == parts and w.OUT == f"/content/{stem}_out"
    assert w.MODEL == "Qwen/Qwen2.5-1.5B-Instruct" and w._is_sha(w.REF)
    assert w.ENV["NANOSERVE_COMPARE_CAP_S"] == "2400"
    assert w.ENV["NANOSERVE_CUDA_TESTS"] == "tests/test_fused_rope_attention.py"
    assert not any("FUSED" in k for k in w.ENV)
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    monkeypatch.setattr(w, "BASE", str(tmp_path))
    monkeypatch.setattr(w, "REPO", str(repo))
    w.ENV["NANOSERVE_SHA"] = ""
    calls = []
    monkeypatch.setattr(
        w, "run", lambda c, env=None, cwd=None: calls.append((c, env)) or 0
    )
    monkeypatch.setattr(
        w.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout="b" * 40)
    )
    assert w.main() == 0
    assert ["git", "checkout", "-q", w.REF] in [c for c, _ in calls]
    repro = [(c, e) for c, e in calls if c[-1].endswith("scripts/repro_t4.py")]
    assert [e["NANOSERVE_PARTS"] for _, e in repro] == ["setup", parts]
    assert all(e["NANOSERVE_SHA"] == "b" * 40 for _, e in repro)
    assert all("NANOSERVE_FUSED_ATTN" not in e for _, e in repro)


def test_the_wrapper_strips_the_variable_from_what_it_runs(monkeypatch):
    w = _load(monkeypatch=monkeypatch)
    monkeypatch.setenv("NANOSERVE_FUSED_ATTN", "0")
    seen = {}

    def fake(cmd, cwd=None, env=None):
        seen.update(env)
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(w.subprocess, "run", fake)
    assert w.run(["true"], {"NANOSERVE_PARTS": "setup"}) == 0
    assert "NANOSERVE_FUSED_ATTN" not in seen
    assert seen["NANOSERVE_PARTS"] == "setup"


def test_the_wrapper_needs_no_future_import():
    """The gate run uploads it behind one line that sets NANOSERVE_FD_MODE;
    a __future__ import would have to come first."""
    src = (ROOT / "scripts" / "t4_fused_default.py").read_text()
    assert "from __future__" not in src
    compile(
        'import os; os.environ["NANOSERVE_FD_MODE"] = "gate"\n' + src, "job", "exec"
    )


def test_the_doc_names_the_wrapper_the_pin_and_the_host(monkeypatch):
    w = _load(monkeypatch=monkeypatch)
    f = flat(prediction())
    assert f"`scripts/t4_fused_default.py` at the commit it pins (`{FIRST_PIN}`)" in f
    # the pin moved once, in a dated addendum written before the session
    assert w.REF != FIRST_PIN
    assert f"The pin moves to `{w.REF}`." in flat(addenda())
    assert flat(addenda()).count("The pin moves to") == 1
    assert f"parts `{w.PARTS}`" in f
    assert "Host: one Modal T4 container with 4 CPU cores and 16 GB of memory" in f
    assert "free credits under a $0 spend limit" in f
    assert "a dated addendum here names the fallback" in f
    assert "Each order is capped at 40 minutes" in f
    assert int(w.ENV["NANOSERVE_COMPARE_CAP_S"]) == 40 * 60


def test_the_pin_has_the_change_and_the_parts(monkeypatch):
    full_history()
    w = _load(monkeypatch=monkeypatch)
    assert git("cat-file", "-e", f"{w.REF}^{{commit}}").returncode == 0
    assert git("merge-base", "--is-ancestor", w.REF, "HEAD").returncode == 0

    def at(path):
        return git("show", f"{w.REF}:{path}").stdout

    assert '"nanoserve_default_unfused"' in at("bench/compare.py")
    repro = at("scripts/repro_t4.py")
    assert '"fused_gate" in PARTS' in repro and '"short_fd" in PARTS' in repro
    assert "def gate_cell" in at("bench/fused_attn_bench.py")
    assert "def engine_default" in at("server/kernels/fused_rope_attention.py")
    assert "fra.engine_default(model)" in at("server/engine.py")
    assert '"fused_attn": _fused_flag(m)' in at("server/service.py")
    # after the pin only the prediction, its tests, the results and the
    # wrapper's pin change, so the run executes the code the doc describes
    assert git("merge-base", "--is-ancestor", FIRST_PIN, w.REF).returncode == 0
    # from the first pin to this one no engine changed: under server/ only
    # the warm-up counter
    moved = git("diff", "--name-only", FIRST_PIN, w.REF).stdout.split()
    assert [f for f in moved if f.startswith("server/")] == [
        "server/kernels/fused_rope_attention.py"
    ]
    diff = git(
        "diff", "-U0", FIRST_PIN, w.REF, "--", "server/kernels/fused_rope_attention.py"
    ).stdout
    changed = [
        ln[1:].strip()
        for ln in diff.splitlines()
        if ln[:1] in "+-" and not ln.startswith(("+++", "---"))
    ]
    assert all(
        "WARM_CALLS" in ln or ln.startswith("#") or ln == "before = FUSED_CALLS"
        for ln in changed
    ), changed
    files = git("diff", "--name-only", w.REF, "HEAD").stdout.split()
    assert all(
        f.startswith(("docs/", "tests/", "results/fused_default/"))
        or f in ("scripts/t4_fused_default.py", "README.md")
        for f in files
    ), files

    # and the wrapper differs from the pinned one in its pin alone
    def no_pin(src):
        return re.sub(r'^REF = "[0-9a-f]+"$', "", src, flags=re.M)

    old = at("scripts/t4_fused_default.py")
    new = (ROOT / "scripts" / "t4_fused_default.py").read_text()
    assert no_pin(old) == no_pin(new) and no_pin(new) != new


# --- the figures the doc quotes ---------------------------------------------


def _fmt(x: float, n: int) -> str:
    return f"{x:.{n}f}"


def test_the_1208_table_is_the_summary():
    s = j("results/plain_t4_summary.json")
    ratio = s["vs_reference"]["short"]["nanoserve"]
    cells = s["cells"]["short"]
    f = flat(prediction())
    ses = j("results/plain_t4_session.json")
    assert ses["sha"].startswith("6ce6717") and "commit `6ce6717`" in f
    for c in ("1", "8"):
        a, b = (_fmt(ratio[c][o]["ratio"], 3) for o in fd.ORDERS)
        assert f"| {c} | {a}, {b} |" in f
    assert set(ratio["32"]) == {"nanoserve_first"}
    assert f"| 32 | {_fmt(ratio['32']['nanoserve_first']['ratio'], 3)} (nanoserve" in f
    assert "the other order hit its time cap" in f
    assert ses["rc"]["short_vllm_first"] == 124

    def cell(o, server, c, key, n):
        return _fmt(cells[o][server][c][key], n)

    v, n = "vllm_first", "nanoserve_first"
    for c, o in (("1", v), ("8", v), ("32", n)):
        row = (
            f"{cell(o, 'nanoserve', c, 'tpot_p50_ms', 2)} against "
            f"{cell(o, 'vllm', c, 'tpot_p50_ms', 2)}"
        )
        assert row in f, row
    for c in ("1", "8"):
        ns = [cell(o, "nanoserve", c, "ttft_p50_ms", 1) for o in (v, n)]
        vl = [cell(o, "vllm", c, "ttft_p50_ms", 1) for o in (v, n)]
        row = f"{ns[0]} and {ns[1]} against {vl[0]} and {vl[1]}"
        assert row in f, row
    row = (
        f"{cell(n, 'nanoserve', '32', 'ttft_p50_ms', 1)} against "
        f"{cell(n, 'vllm', '32', 'ttft_p50_ms', 1)}"
    )
    assert row in f, row
    assert "mostly the decode step: 17.15 ms a token against 15.49" in f


def test_the_1208_session_ran_without_the_launch_on_a_modal_t4():
    s = j("results/plain_t4_session.json")
    assert s["platform"].startswith("Modal T4 container with 4 CPUs (T4C4)")
    for o in fd.ORDERS:
        d = j(f"results/plain_t4_short_{o}.json")
        assert "NANOSERVE_FUSED_ATTN" not in d["environment"]["nanoserve_env"]
        assert "NANOSERVE_GRAPH_PREFILL" not in d["environment"]["nanoserve_env"]
        assert d["environment"]["vllm"] == fd.VLLM_VERSION
        assert d["args"]["max_tokens"] == 128 and d["args"]["warmup"] == 8
        cmds = {
            " ".join(c["cmd"]) for c in d["cells"] if c["server"].startswith("nano")
        }
        assert cmds and all(
            "--engine paged_fused_graph_compiled" in c and "--prefix-cache" not in c
            for c in cmds
        )
    f = flat(prediction())
    assert "This is the shape the 2026-12-08 session ran on." in f
    assert "No prefix cache and no captured prefill on nanoserve, as on 2026-12-08" in f


def test_the_ablation_figures_are_the_summary():
    a = j("results/repro_t4/summary.json")["ablate"]
    f = flat(prediction())
    r8, r32 = (a["fused_attn"][c]["vs_full"] for c in ("8", "32"))
    assert f"{_fmt(r8['ratio'], 3)} times the launch-off tokens/s" in f
    assert f"and {_fmt(r32['ratio'], 3)} at 32, ranges apart" in f
    for r in (r8, r32):
        assert r["apart"] and r["same_sign_in_every_block"]
    # milliseconds a token per row: the batch over tokens/s
    ms = {
        (n, c): 1000 * int(c) / a[n][c]["mean"]
        for n in ("full", "fused_attn")
        for c in ("8", "32")
    }
    want = (
        f"{_fmt(ms['full', '8'], 2)} to {_fmt(ms['fused_attn', '8'], 2)} ms a token "
        f"at 8 and {_fmt(ms['full', '32'], 2)} to {_fmt(ms['fused_attn', '32'], 2)} "
        f"at 32: {_fmt(ms['full', '8'] - ms['fused_attn', '8'], 2)} and "
        f"{_fmt(ms['full', '32'] - ms['fused_attn', '32'], 2)} ms less"
    )
    assert want in f, want


def test_the_micro_and_exactness_figures_are_the_files():
    m = j("results/fused_attn_micro_t4_short.json")
    assert m["args"]["ctx"] == [128]
    saved = {
        r["B"]: r["ms_per_step"]["unfused_s1"]["min"]
        - r["ms_per_step"]["fused_s1"]["min"]
        for r in m["rows"]
    }
    f = flat(prediction())
    want = (
        f"takes {_fmt(saved[8], 2)} ms less per step at batch 8 and "
        f"{_fmt(saved[32], 2)} at batch 32"
    )
    assert want in f, want
    assert j("results/fused_attn_correct.json")["all_pass"] is True
    e = j("results/fused_attn_serve_t4.json")["engines"]
    assert {k: (v["rows_token_exact"], v["rows"]) for k, v in e.items()} == {
        "paged_fused_graph": (32, 32),
        "paged_fused_graph_compiled": (32, 32),
    }
    assert "served 32 of 32 rows token-exact on both graphed engines" in f


def test_the_saving_band_brackets_what_was_measured():
    a = j("results/repro_t4/summary.json")["ablate"]
    served = [
        1000 * int(c) * (1 / a["full"][c]["mean"] - 1 / a["fused_attn"][c]["mean"])
        for c in ("8", "32")
    ]
    m = j("results/fused_attn_micro_t4_short.json")
    micro = [
        r["ms_per_step"]["unfused_s1"]["min"] - r["ms_per_step"]["fused_s1"]["min"]
        for r in m["rows"]
    ]
    lo, hi = fd.PRED_TPOT_DELTA_MS
    assert all(-hi < x < -lo for x in served + micro)
    assert _fmt(min(served + micro), 2) == "1.03"
    assert _fmt(max(served + micro), 2) == "1.32"
    f = flat(prediction())
    assert "takes the saving per step as 0.7 to 1.5 ms at every batch" in f
    assert "around the 1.03 to 1.32 ms the ablation and the micro bench measured" in f


# --- the doc's bands are the scorer's ---------------------------------------


def _band(b, n=2):
    return f"{b[0]:.{n}f} to {b[1]:.{n}f}"


def test_the_prediction_quotes_the_scored_bands():
    f = flat(prediction())
    a, b, c = fd.PRED_DEFAULT_OVER_UNFUSED, fd.PRED_UNFUSED_OVER_VLLM, None
    assert (
        f"3. Tokens/s, default over launch off: {_band(a[1])} at concurrency 1, "
        f"{_band(a[8])} at 8, {_band(a[32])} at 32. At 8 the ranges are apart in "
        "each order."
    ) in f
    assert (
        f"4. Tokens/s, launch off over vLLM: {_band(b[1])} at 1, {_band(b[8])} at 8, "
        f"{_band(b[32])} at 32."
    ) in f
    c = fd.PRED_DEFAULT_OVER_VLLM
    assert (
        f"5. Tokens/s, default over vLLM: {_band(c[1])} at 1, {_band(c[8])} at 8, "
        f"{_band(c[32])} at 32."
    ) in f
    lo, hi = fd.PRED_TPOT_DELTA_MS
    assert (
        f"6. Time per output token p50, default minus launch off: −{-lo:.1f} to "
        f"−{-hi:.1f} ms at each concurrency."
    ) in f
    lo, hi = fd.PRED_TTFT_C1_DELTA_MS
    assert -lo == hi == 3.0
    assert (
        "7. Time to first token p50 at concurrency 1: the default within 3 ms of "
        f"launch off, and {_band(fd.PRED_TTFT_C1_OVER_VLLM)} times vLLM's."
    ) in f
    lo, hi = fd.PRED_VLLM_VS_1208
    assert round(1 - lo, 2) == round(hi - 1, 2) == 0.04
    assert "10. vLLM's tokens/s is within 4% of its 2026-12-08 mean" in f
    assert (fd.TARGET_C8, fd.TARGET_C1, fd.TARGET_TTFT) == (0.90, 1.00, 1.10)
    assert "9. The roadmap row for concurrency 8 (0.90) is met in each order." in f
    assert "within 1.10 times vLLM's at concurrency 1) is not met" in f
    assert "No call on the concurrency 1 row (1.00)." in f
    assert fd.VLLM_1208 == "results/plain_t4_summary.json"
    assert fd.RUNS == 3 and fd.CONCURRENCY == (1, 8, 32) and fd.GATE_CELLS == 9
    assert "concurrency 1, 8 and 32, 3 runs per cell after 8 warm-up requests" in f
    assert "all nine gate cells pass" in f


def test_the_decision_rule_is_written_down():
    f = flat(prediction())
    for line in (
        "If item 2 fails in the scored session, the default goes back to off",
        "slower than launch off with the ranges apart in each order, the same.",
        "Otherwise the default stays. A gain is claimed at a concurrency only where "
        "the default is faster with the ranges apart in each order.",
        "A roadmap row is called met only when it is met in each order by the "
        "default server",
        "One rerun of the whole session is allowed if a part fails for a reason "
        "outside the code",
    ):
        assert line in f, line


def test_the_doc_describes_the_gate_the_bench_runs():
    from bench import fused_attn_bench as fab

    f = flat(prediction())
    assert fab.GATE_ENGINES == (
        "paged_fused",
        "paged_fused_graph",
        "paged_fused_graph_compiled",
    )
    assert fab.GATE_BATCHES == (1, 8, 32)
    assert len(fab.GATE_ENGINES) * len(fab.GATE_BATCHES) == fd.GATE_CELLS
    assert fab.gate_lengths(4, 64) == [64, 56, 48, 40]
    assert "at max batch 1, 8 and 32, nine cells" in f
    assert "greedy requests of 64, 56, 48 and 40 tokens by request index" in f
    assert "`python -m bench.fused_attn_bench gate`" in f
    repro = (ROOT / "scripts" / "repro_t4.py").read_text()
    assert "bench.fused_attn_bench gate --model {MODEL} " in repro
    assert '"--max-tokens 64 --out {OUT}/fused_gate.json"' in repro


def test_the_servers_and_orders_are_the_scripts():
    f = flat(prediction())
    assert fd.ARMS["default"].endswith("+prefill_first+skip_idle")
    assert fd.ARMS["unfused"] == fd.ARMS["default"] + "+unfused"
    assert "Two orders: vLLM, default, launch off; then launch off, default, vLLM." in f
    repro = (ROOT / "scripts" / "repro_t4.py").read_text()
    assert '("vllm_first", "vllm nanoserve_default nanoserve_default_unfused")' in repro
    assert (
        '("nanoserve_first", "nanoserve_default_unfused nanoserve_default vllm")'
        in repro
    )


def test_readme_and_design_point_at_the_doc():
    readme = " ".join((ROOT / "README.md").read_text().split())
    assert "the paged fused engines' default on CUDA since" in readme
    assert "[docs/fused_default.md](docs/fused_default.md)" in readme
    design = " ".join((ROOT / "DESIGN.md").read_text().split())
    assert "unset: on for the single-device paged fused engines on CUDA" in design


# --- 2026-12-14: the gate's first run before the merge -----------------------


def test_the_first_gate_run_is_what_the_addendum_says(monkeypatch):
    w = _load(monkeypatch=monkeypatch)
    f = flat(addenda())
    setup = j(f"{GATE_PR}/run1/setup.result.json")
    assert setup["sha"].startswith(FIRST_PIN) and setup["dirty"] == ""
    assert "Tesla T4" in setup["nvidia_smi"]
    assert f"on this pull request's code at `{FIRST_PIN}` on a Modal T4C4" in f
    done = j(f"{GATE_PR}/run1/done.result.json")
    assert done["rc"] == {"cuda": 1, "fused_gate": 1}
    assert "Both parts still ended rc 1" in f
    g = j(f"{GATE_PR}/run1/fused_gate.json")
    cells = g["cells"]
    assert len(cells) == fd.GATE_CELLS and g["variable_unset"] and not g["all_pass"]
    # the tokens: every request, every cell
    assert all(
        c["rows_token_exact"] == c["requests"] == c["rows_full_length"]
        and c["first_divergence"] is None
        and (c["flag_off"], c["flag_default"]) == ("0", "1")
        and c["launches_off"] == 0
        for c in cells
    )
    assert sorted({c["requests"] for c in cells}) == [2, 16, 64]
    assert "(2, 16 and 64 requests per engine)" in f
    # what failed: the count on both graphed engines, and nothing else
    failed = [c for c in cells if not c["pass"]]
    assert len(failed) == 6 and "Six cells failed" in f
    assert {c["engine"] for c in failed} == {
        "paged_fused_graph",
        "paged_fused_graph_compiled",
    }
    assert all(c["kernel_launches_default"] == 0 for c in failed)
    eager = [c["kernel_launches_default"] for c in cells if c["pass"]]
    assert eager == [3304, 3332, 3556]
    assert "counted 3,304, 3,332 and 3,556" in f
    cuda = j(f"{GATE_PR}/run1/cuda.result.json")
    assert (cuda["tests"], cuda["failures"], cuda["errors"], cuda["skipped"]) == (
        42,
        1,
        0,
        0,
    )
    assert "41 of the 42 kernel tests passed" in f
    name = "test_tensor_core_serving_warms_and_compiles_fp16_dots"
    log = (ROOT / GATE_PR / "run1" / "cuda_tests.txt").read_text()
    assert f"`{name}`" in f and name in log
    assert "At index 0 diff: ('f32', 'f32') != ('f16', 'f16')" in log
    assert w.REF in f


def test_the_same_test_fails_at_main_on_a_t4():
    f = flat(addenda())
    r = j(f"{GATE_PR}/main_t4/result.json")
    assert r["sha"].startswith("c21bff7") and "main (`c21bff7`) on a T4" in f
    assert r["info"] == {
        "torch": "2.15.0+cu132",
        "triton": "3.9.0",
        "gpu": "Tesla T4",
        "capability": [7, 5],
    }
    assert "Triton 3.9.0" in f and "(a T4 is 7.5)" in f
    assert r["rc"]["pytest"] == 1
    log = (ROOT / GATE_PR / "main_t4" / "cuda_tests.txt").read_text()
    assert "1 failed, 41 passed" in log
    assert "At index 0 diff: ('f32', 'f32') != ('f16', 'f16')" in log
    # main is where this pull request's change is absent
    full_history()
    src = git("show", f"{r['sha']}:server/kernels/fused_rope_attention.py").stdout
    assert src and "def engine_default" not in src


def test_the_addendum_describes_the_gate_at_the_new_pin():
    from bench import fused_attn_bench as fab
    from server.kernels import fused_rope_attention as fra

    f = flat(addenda())
    assert "starts its count before the engine is built" in f
    assert "(`WARM_CALLS`)" in f and fra.WARM_CALLS == 0
    src = inspect.getsource(fab.gate_once)
    assert src.index("fra.WARM_CALLS, fra.FALLBACK_CALLS") < src.index("eng_cls(")
    assert "The ten items, their bands and the rule" in f
    design = flat((ROOT / "DESIGN.md").read_text())
    assert "on a T4 flag 3 is the grouped kernel with fp32 dots" in design


# --- 2026-12-14: the gate's second run, at the new pin -----------------------

ADDENDUM_1_BYTES = 14468
ADDENDUM_1_SHA256 = "7aa939c26f5185729f588cd7a5c8cd9d6a9ab032edba90c5c6c30f14f294efd5"


def test_the_first_addendum_is_a_byte_prefix_too():
    """Pushed at 33e1e2c (2026-12-14 04:28:05Z), before the second run."""
    raw = DOC.read_bytes()
    assert hashlib.sha256(raw[:ADDENDUM_1_BYTES]).hexdigest() == ADDENDUM_1_SHA256
    assert raw[ADDENDUM_1_BYTES:].startswith(b"\n## 2026-12-14: the gate's second run")


def test_the_second_gate_run_is_what_the_addendum_says(monkeypatch):
    from bench import fused_attn_bench as fab

    w = _load(monkeypatch=monkeypatch)
    f = flat(DOC.read_bytes()[ADDENDUM_1_BYTES:].decode())
    setup = j(f"{GATE_PR}/run2/setup.result.json")
    assert setup["sha"].startswith(w.REF) and setup["dirty"] == ""
    assert "Tesla T4" in setup["nvidia_smi"] and setup["vllm"].startswith("0.34.0")
    assert f"on a Modal T4C4 at `{w.REF}`" in f
    done = j(f"{GATE_PR}/run2/done.result.json")
    assert done["parts"] == ["cuda", "fused_gate"]
    assert done["rc"] == {"cuda": 0, "fused_gate": 0}
    cuda = j(f"{GATE_PR}/run2/cuda.result.json")
    assert (cuda["tests"], cuda["failures"], cuda["errors"], cuda["skipped"]) == (
        43,
        0,
        0,
        0,
    )
    assert "All 43 kernel tests passed, none skipped." in f
    g = j(f"{GATE_PR}/run2/fused_gate.json")
    cells = g["cells"]
    assert g["all_pass"] and g["variable_unset"] and g["engine_default"]
    assert g["env"]["git"] == w.REF[:7] and g["env"]["git_dirty"] is False
    assert [(c["engine"], c["max_batch"]) for c in cells] == [
        (e, b) for e in fab.GATE_ENGINES for b in fab.GATE_BATCHES
    ]
    assert len(cells) == fd.GATE_CELLS and "All nine cells passed." in f
    assert all(
        c["pass"]
        and c["rows_token_exact"] == c["requests"] == c["rows_full_length"]
        and c["requests"] == 2 * c["max_batch"]
        and c["first_divergence"] is None
        and (c["flag_off"], c["flag_default"]) == ("0", "1")
        and c["launches_off"] == 0
        and c["fallback_launches_default"] == 0
        and c["warm_launches_default"] == 4
        for c in cells
    )
    by = {
        e: [
            (c["kernel_launches_default"], c["kernel_launches_build_default"])
            for c in cells
            if c["engine"] == e
        ]
        for e in fab.GATE_ENGINES
    }
    assert by["paged_fused"] == [(3304, 0), (3332, 0), (3556, 0)]
    assert "3,304, 3,332 and 3,556 times" in f and "none of them while" in f
    layers = 28
    graphed = [(3 * layers * n, 3 * layers * n) for n in (1, 4, 6)]
    assert by["paged_fused_graph"] == graphed == by["paged_fused_graph_compiled"]
    assert [n for n, _ in graphed] == [84, 336, 504]
    assert "ran it 84, 336 and 504 times, all while the engine was built" in f
    assert "three forwards of the 28 layers for each of the 1, 4 and 6 batch sizes" in f
    assert "The warm-up launched 4 times in each default arm" in f
    # the scorer reads the same files the same way
    assert fd.gate_ok(fd.session(str(ROOT / GATE_PR / "run2"))) is True
    assert fd.gate_ok(fd.session(str(ROOT / GATE_PR / "run1"))) is False
