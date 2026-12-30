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
from tests.test_readme_numbers import directed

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
SECOND_PIN = "d5e5d8a2d8f7"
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
    # the pin moved twice, each time in a dated addendum written before the
    # session; the last move names the commit the wrapper runs
    a = flat(addenda())
    assert w.REF not in (FIRST_PIN, SECOND_PIN)
    assert f"The pin moves to `{SECOND_PIN}`." in a
    assert f"The pin moves again, to `{w.REF}`." in a
    assert a.index(f"The pin moves to `{SECOND_PIN}`.") < a.index("The pin moves again")
    assert len(re.findall(r"The pin moves\b", a)) == 2
    assert "The scored session runs `scripts/t4_fused_default.py` at that commit" in a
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
    assert git("merge-base", "--is-ancestor", FIRST_PIN, SECOND_PIN).returncode == 0
    assert git("merge-base", "--is-ancestor", SECOND_PIN, w.REF).returncode == 0

    def server_files(a, b):
        names = git("diff", "--name-only", a, b).stdout.split()
        return sorted(f for f in names if f.startswith("server/"))

    def changed_lines(a, b, path):
        diff = git("diff", "-U0", a, b, "--", path).stdout
        return [
            ln[1:].strip()
            for ln in diff.splitlines()
            if ln[:1] in "+-" and not ln.startswith(("+++", "---"))
        ]

    # first pin to second: no engine changed; under server/ only the
    # warm-up counter
    fra_py = "server/kernels/fused_rope_attention.py"
    assert server_files(FIRST_PIN, SECOND_PIN) == [fra_py]
    warm = changed_lines(FIRST_PIN, SECOND_PIN, fra_py)
    assert all(
        "WARM_CALLS" in ln or ln.startswith("#") or ln == "before = FUSED_CALLS"
        for ln in warm
    ), warm
    # second pin to this one: engine_default's two refusals and
    # decode_gemm's note, and nothing else under server/
    assert server_files(SECOND_PIN, w.REF) == ["server/decode_gemm.py", fra_py]
    code = [
        ln
        for ln in changed_lines(SECOND_PIN, w.REF, fra_py)
        if ln.startswith(("and ", "FUSED", "return", "def ", "if ", "import "))
    ]
    assert code == [
        'and not getattr(runner, "pipeline", False)',
        'and getattr(runner, "lora", None) is None',
    ], code
    gemm = changed_lines(SECOND_PIN, w.REF, "server/decode_gemm.py")
    assert not any(ln.startswith("-") for ln in gemm)
    assert "elif _fused_attention(model):" in gemm
    assert "def _fused_attention(model) -> bool:" in gemm
    other = [
        f
        for f in git("diff", "--name-only", SECOND_PIN, w.REF).stdout.split()
        if not f.startswith(("server/", "tests/", "docs/", "results/"))
    ]
    assert sorted(other) == [
        "scripts/gpu_run.py",
        "scripts/kaggle_gemv.py",
        "scripts/kaggle_vllm_compare.py",
        "scripts/t4_fused_default.py",
    ], other
    # up to the outcome's merge; later work changes code again
    files = git("diff", "--name-only", w.REF, OUTCOME_MERGED).stdout.split()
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
    f = flat(DOC.read_bytes()[ADDENDUM_1_BYTES:ADDENDUM_2_BYTES].decode())
    setup = j(f"{GATE_PR}/run2/setup.result.json")
    assert setup["sha"].startswith(SECOND_PIN) and setup["dirty"] == ""
    assert "Tesla T4" in setup["nvidia_smi"] and setup["vllm"].startswith("0.34.0")
    assert w.REF != SECOND_PIN and f"on a Modal T4C4 at `{SECOND_PIN}`" in f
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
    assert g["env"]["git"] == SECOND_PIN[:7] and g["env"]["git_dirty"] is False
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


# --- 2026-12-14: the verifier's first read, the pin moves again --------------

ADDENDUM_2_BYTES = 15615
ADDENDUM_2_SHA256 = "8fc97425dd4cf83ef1f5557be058efd42ffc04f7d7df148bce3f10337fc43bfe"


def third() -> str:
    return flat(DOC.read_bytes()[ADDENDUM_2_BYTES:ADDENDUM_3_BYTES].decode())


def test_the_second_addendum_is_a_byte_prefix_too():
    """Pushed at 34a9909 (2026-12-14 06:14:35Z)."""
    raw = DOC.read_bytes()
    assert hashlib.sha256(raw[:ADDENDUM_2_BYTES]).hexdigest() == ADDENDUM_2_SHA256
    assert raw[ADDENDUM_2_BYTES:].startswith(
        b"\n## 2026-12-14: the verifier's first read, and the pin moves again"
    )


def test_the_third_addendum_says_what_the_code_does(monkeypatch):
    from server import decode_gemm
    from server.kernels import fused_rope_attention as fra

    w = _load(monkeypatch=monkeypatch)
    f = third()
    assert "It now refuses a runner with `pipeline` set" in f
    assert "It also refuses a runner with LoRA adapters loaded" in f
    src = inspect.getsource(fra.engine_default)
    assert 'not getattr(runner, "pipeline", False)' in src
    assert 'getattr(runner, "lora", None) is None' in src
    assert "merging covers gate/up only and q/k/v stay apart" in f
    assert "`decode_gemm.apply` now says so in a note" in f
    assert "merge: gate/up only" in inspect.getsource(decode_gemm.apply)
    assert "The variable set to anything counts as set, the empty string included" in f
    assert f"- Run 1 ran `{FIRST_PIN}`, the first pin." in f
    assert f"- Run 2 ran `{SECOND_PIN}`, the second." in f
    assert f"- Run 3 runs `{w.REF}`" in f
    assert "The ten items, their bands and the rule" in f


def test_the_older_scripts_and_their_results_are_the_ones_named():
    f = third()
    scripts = ROOT / "scripts"
    # pinned: named, and each does carry a pinned commit
    pinned = ["t4_vllm_plain", "colab_ttft", "one_gpu_7b"] + sorted(
        p.stem for p in scripts.glob("l4_*.py")
    )
    # scripts added after this doc carry their own pins and tests
    later = {"l4_tp", "l4_tp_graph"}
    assert len(set(pinned) - later) == 10 and "the seven `scripts/l4_*.py`" in f
    for name in pinned:
        src = (scripts / f"{name}.py").read_text()
        assert re.search(
            r'^(REF|SHA|FIX_SHA) = "[0-9a-f]{12,40}"(  #.*)?$', src, re.M
        ), name
        if not name.startswith("l4_"):
            assert f"`scripts/{name}.py`" in f
    # unpinned and changed: named, set the variable, and their results exist
    named = {
        "kaggle_vllm_compare": [
            "compare_t4_vllm_first*.json",
            "compare_t4_nanoserve_first*.json",
            "compare_t4_tp*.json",
            "compare_t4_fuse_*",
            "fusedpc_t4_short_*",
            "gprefill_t4_*",
            "beat_screen_t4_*",
            "beat_graph_t4_*",
            "loopprof_t4/",
        ],
        "kaggle_gemv": [
            "gemv_check_t4.json",
            "gemv_check_t4_gemv_small.json",
            "gemv_check_t4_v1.json",
        ],
        "gpu_run": [
            "repeat.json",
            "match.json",
            "sweep_0.5B.json",
            "sweep_1.5B.json",
            "sweep_3B.json",
            "scale_serve.json",
            "storm.json",
            "storm_cpp.json",
            "latency_graph.json",
            "latency.json",
            "summary.txt",
        ],
    }
    for name, files in named.items():
        src = (scripts / f"{name}.py").read_text()
        assert f"`scripts/{name}.py`" in f
        assert 'os.environ.setdefault("NANOSERVE_FUSED_ATTN", "0")' in src
        for pat in files:
            assert f"`{pat}`" in f or f"`results/{pat}`" in f, pat
            hits = list((ROOT / "results").glob(pat.rstrip("/")))
            assert hits, pat
    # and no other script that names one of the four engines lacks both a
    # pin and the variable (the pipeline diagnostic builds on a runner the
    # default refuses)
    for path in sorted(scripts.glob("*.py")):
        src = path.read_text()
        if path.stem in pinned or path.stem in named or "paged_fused" not in src:
            continue
        assert "NANOSERVE_FUSED_ATTN" in src or path.stem in (
            "pp_serve_diag",
            "kaggle_attn",
            "kaggle_specprof",
        ), path.name
    # the gemv results ran with the launch off: recorded before it could be on
    g = j("results/gemv_check_t4.json")
    assert g["env"]["git"] == "37871ae"
    full_history()
    assert git("merge-base", "--is-ancestor", "37871ae", FIRST_PIN).returncode == 0


# --- 2026-12-14: the gate's third run, at the third pin ----------------------

ADDENDUM_3_BYTES = 19765
ADDENDUM_3_SHA256 = "75f7c79985ffc3e295412ff1b42d1aaa091c80b3d55c10fbd8cf0dfb20e8c6fd"


def test_the_third_addendum_is_a_byte_prefix_too():
    """Pushed at 9ab7953 (2026-12-14 10:07:44Z), before the third run."""
    raw = DOC.read_bytes()
    assert hashlib.sha256(raw[:ADDENDUM_3_BYTES]).hexdigest() == ADDENDUM_3_SHA256
    assert raw[ADDENDUM_3_BYTES:].startswith(b"\n## 2026-12-14: the gate's third run")


def test_the_third_gate_run_is_on_the_commit_the_session_runs(monkeypatch):
    from bench import fused_attn_bench as fab

    w = _load(monkeypatch=monkeypatch)
    f = flat(DOC.read_bytes()[ADDENDUM_3_BYTES:].decode())
    setup = j(f"{GATE_PR}/run3/setup.result.json")
    assert setup["sha"].startswith(w.REF) and setup["dirty"] == ""
    assert "Tesla T4" in setup["nvidia_smi"] and setup["vllm"].startswith("0.34.0")
    assert f"on a Modal T4C4 at `{w.REF}`" in f
    assert "This run is on the commit the scored session runs." in f
    done = j(f"{GATE_PR}/run3/done.result.json")
    assert done["parts"] == ["cuda", "fused_gate"]
    assert done["rc"] == {"cuda": 0, "fused_gate": 0}
    cuda = j(f"{GATE_PR}/run3/cuda.result.json")
    assert (cuda["tests"], cuda["failures"], cuda["errors"], cuda["skipped"]) == (
        43,
        0,
        0,
        0,
    )
    assert "All 43 kernel tests passed, none skipped." in f
    g = j(f"{GATE_PR}/run3/fused_gate.json")
    cells = g["cells"]
    assert g["all_pass"] and g["variable_unset"] and g["engine_default"]
    assert g["env"]["git"] == w.REF[:7] and g["env"]["git_dirty"] is False
    assert [(c["engine"], c["max_batch"]) for c in cells] == [
        (e, b) for e in fab.GATE_ENGINES for b in fab.GATE_BATCHES
    ]
    assert len(cells) == fd.GATE_CELLS and "All nine cells passed" in f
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
    # the same counts as the second run, cell for cell
    keys = (
        "engine",
        "max_batch",
        "kernel_launches_default",
        "kernel_launches_build_default",
    )
    second = j(f"{GATE_PR}/run2/fused_gate.json")["cells"]
    assert [[c[k] for k in keys] for c in cells] == [
        [c[k] for k in keys] for c in second
    ]
    assert "with the same counts as the second run" in f
    assert "3,304, 3,332 and 3,556 times" in f and "84, 336 and 504 times" in f
    assert fd.gate_ok(fd.session(str(ROOT / GATE_PR / "run3"))) is True


# --- 2026-12-14: the outcome --------------------------------------------------

ADDENDUM_4_BYTES = 20552
ADDENDUM_4_SHA256 = "ac4b1dde26524ea3584c58e417f87d2e98861f11771083a93d0076e5339d67d9"
MERGED = "bbe1eb99a51794505dfcfa40c4ed2bac17be4ab4"
SESSION = "results/fused_default/session"
SUMMARY = "results/fused_default/summary.json"
MINUS = "−"


def test_the_fourth_addendum_is_a_byte_prefix_too():
    """Pushed at f197863 (2026-12-14 11:49:38Z) and merged as bbe1eb9,
    before the scored session was spawned (12:56:33Z): everything the
    session was held to is the head of the file."""
    raw = DOC.read_bytes()
    assert hashlib.sha256(raw[:ADDENDUM_4_BYTES]).hexdigest() == ADDENDUM_4_SHA256
    assert raw[ADDENDUM_4_BYTES:].startswith(b"\n## 2026-12-14: the outcome\n")
    merged = subprocess.run(
        ["git", "show", f"{MERGED}:docs/fused_default.md"],
        cwd=ROOT,
        capture_output=True,
    )
    assert merged.returncode == 0, merged.stderr
    assert merged.stdout == raw[:ADDENDUM_4_BYTES]


def outcome() -> str:
    return flat(DOC.read_bytes()[ADDENDUM_4_BYTES:].decode())


def _summary() -> dict:
    return j(SUMMARY)


def _pairs(c: int) -> list[dict]:
    return [_summary()["session"]["cells"][str(c)][o] for o in fd.ORDERS]


def _two(values, fmt: str = "{:.3f}", sep: str = " and ") -> str:
    return sep.join(fmt.format(v).replace("-", MINUS) for v in values)


def test_the_committed_summary_is_the_scorer_on_the_session_files():
    out = fd.summarize(str(ROOT / SESSION), vllm_1208_path=str(ROOT / fd.VLLM_1208))
    assert json.loads(json.dumps(out)) == _summary()
    assert fd.render(out) == (ROOT / "results/fused_default/summary.md").read_text()
    # the scorer is the one that was pinned before the session ran: no code
    # changed up to the outcome's merge, and the scorer's files not since
    w = _load()
    assert (
        git(
            "diff", "--quiet", w.REF, OUTCOME_MERGED, "--", "bench/", "server/"
        ).returncode
        == 0
    )
    scorer = ("bench/fused_default_summary.py", "bench/repro_summary.py")
    assert git("diff", "--quiet", w.REF, "HEAD", "--", *scorer).returncode == 0
    assert "`python -m bench.fused_default_summary` as it was at the pin" in outcome()


def test_the_session_is_the_one_the_outcome_describes(monkeypatch):
    w = _load(monkeypatch=monkeypatch)
    f = outcome()
    setup = j(f"{SESSION}/setup.result.json")
    done = j(f"{SESSION}/done.result.json")
    assert setup["sha"].startswith(w.REF) and setup["dirty"] == ""
    assert setup["nvidia_smi"].startswith("Tesla T4, 15360 MiB, 620.70.10")
    assert setup["vllm"].startswith("0.34.0")
    assert (
        f"ran once, on a Modal T4C4 at `{w.REF}` (spawned 12:56:33Z; the wrapper "
        f"as it is on main at `{MERGED[:7]}`, unmodified; GPU `Tesla T4, 15360 "
        "MiB, 620.70.10`, vLLM `0.34.0`, clean tree)"
    ) in f
    # main's wrapper is the working tree's: the session ran what is here
    at_main = git("show", f"{MERGED}:scripts/t4_fused_default.py").stdout
    assert at_main == (ROOT / "scripts" / "t4_fused_default.py").read_text()
    assert done["parts"] == ["cuda", "fused_gate", "short_fd"]
    assert set(done["rc"].values()) == {0} and len(done["rc"]) == 4
    caps = [j(f"{SESSION}/short_fd_{o}.result.json")["minutes"] for o in fd.ORDERS]
    start = j(f"{SESSION}/fused_gate.result.json")["minutes"]
    cap_min = int(w.ENV["NANOSERVE_COMPARE_CAP_S"]) / 60
    assert caps[0] - start < cap_min and caps[1] - caps[0] < cap_min
    assert "Every part ended rc 0 and neither order reached its cap" in f
    assert (
        f"the parts took {done['minutes']} minutes after a {setup['minutes']} "
        "minute setup. No rerun was taken."
    ) in f
    s = _summary()["session"]
    assert set(s["git"].values()) == {w.REF[:7]}
    assert not any(s["variable_in_env"].values())


def test_the_outcome_table_is_the_summary():
    f = outcome()
    for c in fd.CONCURRENCY:
        x = _pairs(c)
        row = " | ".join(
            [
                str(c),
                _two([a["vllm"]["mean"] for a in x], "{:,.1f}", ", "),
                _two([a["default"]["mean"] for a in x], "{:,.1f}", ", "),
                _two([a["unfused"]["mean"] for a in x], "{:,.1f}", ", "),
                _two([a["default_over_unfused"] for a in x], sep=", "),
                _two([a["default_over_vllm"] for a in x], sep=", "),
                _two([a["unfused_over_vllm"] for a in x], sep=", "),
            ]
        )
        assert f"| {row} |" in f, row
        for a in x:
            assert a["default_unfused_apart"] and a["default_vllm_apart"]
            assert a["default"]["min"] > a["unfused"]["max"]
            assert a["default"]["max"] < a["vllm"]["min"]
    assert (
        "In all six cells the default's runs are apart from launch off's and "
        "from vLLM's: faster than launch off, slower than vLLM."
    ) in f


def test_each_item_line_is_the_scorers_verdict():
    text = DOC.read_bytes()[ADDENDUM_4_BYTES:].decode()
    part = text[text.index("### Item by item") : text.index("### What follows")]
    lines = dict(re.findall(r"(?m)^(\d+)\. (Hit|Miss)\b", part))
    p = _summary()["predict"]
    assert p["complete"] is True and sorted(p["items"], key=int) == [
        str(i) for i in range(1, 11)
    ]
    assert lines == {k: "Hit" if v["hit"] else "Miss" for k, v in p["items"].items()}
    misses = [k for k, v in p["items"].items() if not v["hit"]]
    assert p["hits"] == 6 and misses == ["3", "5", "6", "7"]
    f = outcome()
    assert "**The default stays, and six of the ten items hit.**" in f
    assert "The four misses are items 3, 5, 6 and 7" in f


def test_the_item_figures_are_the_summary():
    f = outcome()
    c1, c8, c32 = (_pairs(c) for c in fd.CONCURRENCY)

    def r(cells, key, **kw):
        return _two([x[key] for x in cells], **kw)

    # item 3
    lo, hi = fd.PRED_DEFAULT_OVER_UNFUSED[1]
    assert (
        f"3. Miss. Default over launch off was {r(c1, 'default_over_unfused')} at "
        f"concurrency 1, below the band ({lo:.2f} to {hi:.2f}). It was in band at "
        f"8 ({r(c8, 'default_over_unfused')}, ranges apart in each order) and at "
        f"32 ({r(c32, 'default_over_unfused')})."
    ) in f
    assert all(x["default_over_unfused"] < lo for x in c1)
    # item 4
    assert (
        f"4. Hit. Launch off over vLLM: {r(c1, 'unfused_over_vllm')} at 1, "
        f"{r(c8, 'unfused_over_vllm')} at 8, {r(c32, 'unfused_over_vllm')} at 32."
    ) in f
    # item 5
    lo, hi = fd.PRED_DEFAULT_OVER_VLLM[1]
    assert (
        f"5. Miss. Default over vLLM was {r(c1, 'default_over_vllm')} at "
        f"concurrency 1, below the band ({lo:.2f} to {hi:.2f}). In band at 8 "
        f"({r(c8, 'default_over_vllm')}) and at 32 ({r(c32, 'default_over_vllm')})."
    ) in f
    assert all(x["default_over_vllm"] < lo for x in c1)
    # item 6
    lo, hi = fd.PRED_TPOT_DELTA_MS
    two = {"fmt": "{:.2f}"}
    assert (
        "6. Miss. Time per output token p50, default minus launch off: "
        f"{r(c1, 'tpot_delta_ms', **two)} ms at "
        f"concurrency 1, against {MINUS}{-lo} to {MINUS}{-hi}. In band at 8 "
        f"({r(c8, 'tpot_delta_ms', **two)}) and at 32 "
        f"({r(c32, 'tpot_delta_ms', **two)})."
    ) in f
    assert all(x["tpot_delta_ms"] > hi for x in c1)
    # item 7
    d = [x["ttft_delta_ms"] for x in c1]
    assert d[0] > 0 > d[1]
    one = {"fmt": "{:.1f}"}
    t = {n: [x[n]["ttft_p50_ms"] for x in c1] for n in fd.ARMS}
    lo, hi = fd.PRED_TTFT_C1_OVER_VLLM
    assert (
        "7. Miss. At concurrency 1 the default's time to first token p50 was "
        f"within 3 ms of launch off ({d[0]:.1f} ms above it and {-d[1]:.1f} ms "
        f"below: {t['default'][0]:.1f} against {t['unfused'][0]:.1f}, "
        f"{t['default'][1]:.1f} against {t['unfused'][1]:.1f}). It was "
        f"{r(c1, 'ttft_default_over_vllm', **two)} times vLLM's "
        f"({_two(t['vllm'], **one)} ms), above the band ({lo:.2f} to {hi:.2f})."
    ) in f
    assert fd.PRED_TTFT_C1_DELTA_MS == (-3.0, 3.0)
    assert all(x["ttft_default_over_vllm"] > hi for x in c1)
    # item 8
    assert [x["default_unfused_text"] for x in c1] == [
        {"prompts": 8, "same": 8, "overlap": 8}
    ] * 2
    assert (
        "8. Hit. At concurrency 1 the default and launch-off servers returned "
        "the same text for 8 of 8 prompts in each order."
    ) in f
    # item 9
    assert (
        f"9. Hit. The concurrency 8 row is met in each order "
        f"({r(c8, 'default_over_vllm')} against {fd.TARGET_C8:.2f}). The time to "
        f"first token row is not ({r(c1, 'ttft_default_over_vllm', **two)} "
        f"against {fd.TARGET_TTFT:.2f})."
    ) in f
    # item 10
    got = _summary()["predict"]["items"]["10"]["measured"]
    assert (
        f"10. Hit. vLLM's tokens/s over its 2026-12-08 mean: {_two(got['1'])} at "
        f"1, {_two(got['8'])} at 8, {_two(got['32'])} at 32."
    ) in f


def test_item_two_says_how_it_came_to_hold(monkeypatch):
    """The gate's history is in the item's own line: it failed at the first
    pin and held only after the gate and one test changed on seeing that
    run. Each clause is checked against the run it names."""
    from bench import fused_attn_bench as fab

    w = _load(monkeypatch=monkeypatch)
    text = DOC.read_bytes()[ADDENDUM_4_BYTES:].decode()
    line = flat(text[text.index("\n2. Hit in the session") : text.index("\n3. Miss")])
    assert line.startswith("2. Hit in the session, and not as first pre-registered.")
    # the session
    s = _summary()["session"]
    cuda, cells = s["cuda"], s["gate"]["cells"]
    assert (cuda["tests"], cuda["failures"], cuda["errors"], cuda["skipped"]) == (
        43,
        0,
        0,
        0,
    )
    assert fd.gate_ok(s) is True and len(cells) == fd.GATE_CELLS == 9
    assert (
        "In the session all 43 kernel tests passed with none skipped and all "
        "nine gate cells passed, with the third run's counts."
    ) in line
    keys = (
        "engine",
        "max_batch",
        "requests",
        "rows_token_exact",
        "rows_full_length",
        "flag_off",
        "flag_default",
        "launches_off",
        "kernel_launches_default",
        "kernel_launches_build_default",
        "warm_launches_default",
        "fallback_launches_default",
        "pass",
    )
    third = j(f"{GATE_PR}/run3/fused_gate.json")["cells"]
    assert [[c[k] for k in keys] for c in cells] == [
        [c[k] for k in keys] for c in third
    ]
    # the first pin
    first = j(f"{GATE_PR}/run1/fused_gate.json")
    assert j(f"{GATE_PR}/run1/setup.result.json")["sha"].startswith(FIRST_PIN)
    cuda1 = j(f"{GATE_PR}/run1/cuda.result.json")
    assert (cuda1["tests"], cuda1["failures"] + cuda1["errors"]) == (42, 1)
    assert sum(1 for c in first["cells"] if not c["pass"]) == 6
    assert len(first["cells"]) == 9 and first["all_pass"] is False
    assert (
        f"At the first pin (`{FIRST_PIN}`) this item failed: 41 of 42 kernel "
        "tests passed and six of nine gate cells failed."
    ) in line
    assert (
        "It held only after the gate's launch count and one test were changed "
        f"on seeing that run, and the pin moved twice, to `{SECOND_PIN}` and "
        f"then to `{w.REF}`, before the session ran."
    ) in line
    # the tokens matched in every cell of every run
    for run in ("run1", "run2", "run3"):
        for c in j(f"{GATE_PR}/{run}/fused_gate.json")["cells"]:
            assert c["rows_token_exact"] == c["requests"] == c["rows_full_length"]
    assert all(c["rows_token_exact"] == c["requests"] for c in cells)
    assert "The tokens matched in every cell of every run, the first included." in line
    # launches at capture and none after; the replay is inference
    graphed = [c for c in cells if c["engine"] != fab.GATE_ENGINES[0]]
    assert len(graphed) == 6
    assert [c["kernel_launches_default"] for c in graphed] == [84, 336, 504] * 2
    assert all(
        c["kernel_launches_default"] == c["kernel_launches_build_default"]
        for c in graphed
    )
    assert (
        "Both graphed engines again counted 84, 336 and 504 launches, all while "
        "the engine was built and none after. That a replay executes the "
        "recorded launch is inference, from the tokens and from the timings "
        "below; no file counts a launch inside a replay."
    ) in line


def test_what_follows_is_the_rule_on_the_summary():
    f = outcome()
    out = _summary()
    assert out["decide"] == {
        "complete": True,
        "gate": True,
        "slower_in_each_order_at": [],
        "gain_claimed_at": [1, 8, 32],
        "default": "stays",
    }
    assert out["decide"] == fd.decide(out["session"])
    assert (
        "The default stays: item 2 held in the scored session and the default "
        "was slower than launch off nowhere."
    ) in f
    gain = {
        c: _two([100 * (x["default_over_unfused"] - 1) for x in _pairs(c)], "{:.1f}%")
        for c in fd.CONCURRENCY
    }
    assert (
        "A gain is claimed at all three concurrencies, each with the ranges "
        f"apart in each order: {gain[1]} at 1, {gain[8]} at 8, {gain[32]} at 32."
    ) in f
    rows = out["scoreboard"]
    assert [rows[k]["met"] for k in ("c8", "c1", "ttft")] == [True, False, False]
    c8, c1 = _pairs(8), _pairs(1)
    off8 = [x["unfused_over_vllm"] for x in c8]
    assert max(off8) < fd.TARGET_C8
    assert (
        f"The roadmap row for concurrency 8 ({fd.TARGET_C8:.2f} of vLLM) is met, "
        f"at {_two(rows['c8']['measured'])}. With the launch off it is not, at "
        f"{_two(off8)}: the launch is what meets it."
    ) in f
    assert all(x["default_vllm_apart"] for x in c1)
    assert (
        f"The row for concurrency 1 ({fd.TARGET_C1:.2f}) is not met: "
        f"{_two(rows['c1']['measured'])}, vLLM ahead with the ranges apart in "
        "each order. The prediction made no call here and said met was the "
        "likelier outcome; it was not."
    ) in f
    assert "No call on the concurrency 1 row (1.00)" in flat(prediction())
    assert "so met is the likelier outcome" in flat(prediction())
    assert (
        f"(within {fd.TARGET_TTFT:.2f} times vLLM's at concurrency 1) is not met: "
        f"{_two(rows['ttft']['measured'], '{:.2f}')}."
    ) in f
    assert "The README's short prompt rows move to this session's figures." in f


def test_what_the_prediction_got_wrong_is_in_the_files():
    f = outcome()
    c1 = _pairs(1)
    save1 = {f"{-x['tpot_delta_ms']:.2f}" for x in c1}
    rest = [-x["tpot_delta_ms"] for c in (8, 32) for x in _pairs(c)]
    lo, hi = fd.PRED_TPOT_DELTA_MS
    assert save1 == {"0.19"}
    assert (
        f"the launch saved 0.19 ms a token there, where the band took {-hi} to "
        f"{-lo} ms at every batch"
    ) in f
    assert f"At 8 and 32 it saved {min(rest):.2f} to {max(rest):.2f} ms" in f
    assert all(-hi <= v <= -lo for v in rest)
    assert "the saving has never been measured at batch 1" in flat(prediction())
    # time to first token against 2026-12-08
    ref = j(fd.VLLM_1208)["cells"]["short"]
    old_n = [ref[o]["nanoserve"]["1"]["ttft_p50_ms"] for o in fd.ORDERS]
    old_v = [ref[o]["vllm"]["1"]["ttft_p50_ms"] for o in fd.ORDERS]
    new_n = [x["default"]["ttft_p50_ms"] for x in c1]
    new_v = [x["vllm"]["ttft_p50_ms"] for x in c1]
    one = {"fmt": "{:.1f}"}
    assert (f"when it was {_two([n / v for n, v in zip(old_n, old_v)], '{:.2f}')}") in f
    assert (
        f"nanoserve's fell from {_two(old_n, **one)} ms to {_two(new_n, **one)}, "
        f"vLLM's from {_two(old_v, **one)} to {_two(new_v, **one)}. The gap went "
        f"from {_two([n - v for n, v in zip(old_n, old_v)], **one)} ms to "
        f"{_two([n - v for n, v in zip(new_n, new_v)], **one)}"
    ) in f
    then = j("results/plain_t4_session.json")
    now = j(f"{SESSION}/setup.result.json")
    assert then["vllm_and_its_torch"].split()[0] == now["vllm"].split()[0] == "0.34.0"
    assert then["gpu"].endswith("620.70.06") and "620.70.10" in now["nvidia_smi"]
    assert (then["nproc"], now["nproc"]) == (4, 20)
    assert (
        "The driver did (`620.70.06` then, `620.70.10` now), and the container "
        "reported 20 CPUs here and 4 on 2026-12-08; whether either is the cause "
        "is not measured."
    ) in f


def test_the_reported_figures_are_the_files():
    f = outcome()
    one = {"fmt": "{:.1f}"}
    c8, c32 = _pairs(8), _pairs(32)

    def t(cells, n):
        return _two([x[n]["ttft_p50_ms"] for x in cells], **one)

    assert (
        f"Time to first token p50 at 8: {t(c8, 'default')} ms for the default, "
        f"{t(c8, 'unfused')} with the launch off, {t(c8, 'vllm')} for vLLM. At "
        f"32: {t(c32, 'default')}, {t(c32, 'unfused')}, {t(c32, 'vllm')}."
    ) in f
    ref = j(fd.VLLM_1208)["cells"]["short"]
    old = {
        n: _two([ref[o][n]["8"]["ttft_p50_ms"] for o in fd.ORDERS], **one)
        for n in ("nanoserve", "vllm")
    }
    assert (
        f"On 2026-12-08 nanoserve's was {old['nanoserve']} ms at 8, and vLLM's "
        f"{old['vllm']}."
    ) in f
    # the one slow run
    d = j(f"{SESSION}/short_fd_nanoserve_first.json")
    runs = {c["server"]: c["runs"] for c in d["cells"] if c["concurrency"] == 32}
    dflt, off = runs[fd.ARMS["default"]], runs[fd.ARMS["unfused"]]
    tps = [r["tokens_per_s"] for r in dflt]
    assert tps[0] == min(tps)
    spread = c32[1]["default"]["spread_pct"]
    assert (
        f"the default's first run was slow: {tps[0]:,.1f} tokens/s with a time to "
        f"first token of {dflt[0]['ttft_p50_ms']:.1f} ms, against {tps[1]:,.1f} "
        f"and {tps[2]:,.1f} in its other two runs. That is the {spread:.1f}% "
        "spread in that cell"
    ) in f
    top_off = max(r["tokens_per_s"] for r in off)
    assert min(tps) > top_off
    assert f"still above launch off's fastest ({top_off:,.1f})" in f
    # power cap and clock
    arms = [x[n] for c in fd.CONCURRENCY for x in _pairs(c) for n in fd.ARMS]
    assert len(arms) == 18
    assert all(
        a["gpu"]["throttle_seen"] == ["sw_power_cap"]
        and a["gpu"]["runs_slowed"] == a["gpu"]["runs_sampled"] == 3
        for a in arms
    )
    mhz = [a["gpu"]["sm_mhz_mean"] for a in arms]
    watts = [a["gpu"]["power_w_mean"] for a in arms]
    assert "1590 MHz" in j(f"{SESSION}/setup.result.json")["nvidia_smi"]
    assert (
        f"The mean clock per arm was {min(mhz):,.0f} to {max(mhz):,.0f} MHz "
        f"against the card's 1,590, at {min(watts):.1f} to {max(watts):.1f} W and "
        f"at most {max(a['gpu']['temp_c_max'] for a in arms):.1f} °C."
    ) in f
    for c in fd.CONCURRENCY:
        for x in _pairs(c):
            clock = {n: x[n]["gpu"]["sm_mhz_mean"] for n in fd.ARMS}
            assert clock["vllm"] < clock["default"] < clock["unfused"]
    assert (
        "In every cell the launch-off arm ran at the highest mean clock and vLLM "
        "at the lowest"
    ) in f
    # text agreement at 8 and 32
    own = [
        x[n]["self_text"]["same"] for cells in (c8, c32) for x in cells for n in fd.ARMS
    ]
    assert all(x[n]["self_text"]["prompts"] == 32 for x in c8 + c32 for n in fd.ARMS)
    assert f"({min(own)} to {max(own)} of 32 prompts the same across" in f
    assert max(own) < 32
    both = {
        c: _two([x["default_unfused_text"]["same"] for x in cells], "{}")
        for c, cells in ((8, c8), (32, c32))
    }
    assert f"agree on {both[8]} of 32 at 8 and on {both[32]} at 32" in f


def test_the_outcomes_limits_are_the_files():
    f = outcome()
    arms = [
        (c, o, n, _summary()["session"]["cells"][str(c)][o][n])
        for c in fd.CONCURRENCY
        for o in fd.ORDERS
        for n in fd.ARMS
    ]
    others = [
        a["spread_pct"]
        for c, o, n, a in arms
        if (c, o, n) != (32, "nanoserve_first", "default")
    ]
    assert len(others) == 17
    assert f"at most {max(others):.2f}% except the one cell above" in f
    c1 = _pairs(1)
    two = {"fmt": "{:.2f}"}

    def gap(n):
        return _two([x[n]["tpot_p50_ms"] - x["vllm"]["tpot_p50_ms"] for x in c1], **two)

    def tpot(n):
        return _two([x[n]["tpot_p50_ms"] for x in c1], **two)

    assert (
        f"At concurrency 1 the engine is {gap('default')} ms a token behind vLLM "
        f"with the launch on ({tpot('default')} ms against {tpot('vllm')}), and "
        f"{gap('unfused')} with it off."
    ) in f
    assert "`paged_fused_cpp` takes the default and is still in no gate." in f


def test_the_outcomes_other_sentences_are_the_files():
    """Lines a changed digit or word slipped past the tests above."""
    f = outcome()
    s = _summary()["session"]
    cells = [x for c in fd.CONCURRENCY for x in _pairs(c)]
    # item 1, clause by clause
    assert fd.valid(s) is True and len(cells) == 6
    assert all(x[n]["runs"] == fd.RUNS == 3 for x in cells for n in fd.ARMS)
    assert all(x[n]["errors"] == 0 for x in cells for n in fd.ARMS)
    assert {x["default"]["fused_attn"] for x in cells} == {"1"}
    assert {x["unfused"]["fused_attn"] for x in cells} == {"0"}
    assert set(s["vllm"].values()) == {fd.VLLM_VERSION} == {"0.34.0"}
    assert (
        "1. Hit. One commit, clean, on a T4 with vLLM 0.34.0; every part rc 0; "
        "three runs and no failed request for each server in each of the six "
        "cells; the variable in no environment; `fused_attn` reported as 1 by "
        "the default server and 0 by the launch-off server in every cell."
    ) in f
    assert "Tokens/s, mean of 3 runs, vLLM first then nanoserve first:" in f
    assert fd.ORDERS == ("vllm_first", "nanoserve_first")
    # the opening verdict
    assert all(x["default_over_unfused"] > 1 for x in cells)
    assert (
        "The gate passed in the session, and at no concurrency was the default "
        "slower than launch off. The four misses are items 3, 5, 6 and 7: the "
        "launch saved far less at concurrency 1 than predicted, and time to "
        "first token came out further from vLLM's than predicted."
    ) in f
    # items 3, 5 and 6 miss at concurrency 1 only
    bands = {
        "default_over_unfused": fd.PRED_DEFAULT_OVER_UNFUSED,
        "default_over_vllm": fd.PRED_DEFAULT_OVER_VLLM,
        "tpot_delta_ms": {c: fd.PRED_TPOT_DELTA_MS for c in fd.CONCURRENCY},
    }
    for key, band in bands.items():
        for c in fd.CONCURRENCY:
            inside = [band[c][0] <= x[key] <= band[c][1] for x in _pairs(c)]
            assert inside == [c != 1] * 2, (key, c)
    assert (
        "**The saving at batch 1.** Items 3, 5 and 6 miss at concurrency 1 only, "
        "and for one reason"
    ) in f
    assert (
        "The prediction said the saving had never been measured at batch 1 and "
        "still gave it the band of batch 8 and 32."
    ) in f
    assert "No step profile was taken at batch 1" in f
    # time to first token: both servers' fell since 2026-12-08, at 1 and at 8
    ref = j(fd.VLLM_1208)["cells"]["short"]
    for c in (1, 8):
        for o, x in zip(fd.ORDERS, _pairs(c)):
            for old, new in (("nanoserve", "default"), ("vllm", "vllm")):
                assert x[new]["ttft_p50_ms"] < ref[o][old][str(c)]["ttft_p50_ms"]
    assert (
        "**Time to first token against vLLM.** The band for the ratio came from "
        "2026-12-08, when it was"
    ) in f
    assert "and the ratio rose because vLLM's own figure fell." in f
    assert (
        "Both fell, so the fall is not all prefill-first and the idle-step skip."
    ) in f
    assert (
        "Time to first token is not comparable with 2026-12-08: both servers' "
        "moved together and the container's CPU count differed."
    ) in f
    # the slow run's cell, and the cap in 3 of 3 runs
    slow = max(
        (x[n]["spread_pct"], c, o, n)
        for c in fd.CONCURRENCY
        for o, x in zip(fd.ORDERS, _pairs(c))
        for n in fd.ARMS
    )
    assert slow[1:] == (32, "nanoserve_first", "default")
    assert "At concurrency 32 with nanoserve first, the default's first run" in f
    assert (
        "The card was at its power cap in every run of every arm (`sw_power_cap` "
        "in 3 of 3 runs for each server in each cell)."
    ) in f
    assert "At 8 and 32 no server repeats its own text on every prompt" in f
    assert (
        "The gain is for `paged_fused_graph_compiled` on short prompts at the "
        "1.5B shape."
    ) in f
    assert fd.ENGINE.startswith("nanoserve/paged_fused_graph_compiled")
    assert "Qwen2.5-1.5B" in j(f"{SESSION}/setup.result.json")["model"]


def test_the_readme_rows_moved_to_the_session():
    readme = " ".join((ROOT / "README.md").read_text().split())
    rows = _summary()["scoreboard"]
    assert [rows[k]["met"] for k in ("c8", "c1", "ttft")] == [True, False, False]
    assert "**The fused launch as the default, on short prompts.**" in readme
    assert (
        "The roadmap's 90% of vLLM at concurrency 8 is met in both orders, and "
        "only with the launch. Its parity row at concurrency 1 is not met."
    ) in readme
    assert "against a target of 1.10, so that row is not met either" in readme
    assert "vLLM is ahead with the ranges apart in every cell." in readme
    assert "The prediction hit six of its ten items." in readme
    assert _summary()["predict"]["hits"] == 6
    assert (
        "The exactness check it merged on failed its first run and passed only "
        "after the check's launch count and one test were changed."
    ) in readme
    # the 2026-12-08 figures are that session's, not the engine's now
    assert (
        "nanoserve in that session, before the fused attention launch was a "
        "default, served 94% and 96%"
    ) in readme
    # each figure in its place, built from the summary and rounded against
    # nanoserve as tests/readme_numbers.json records: our share of vLLM, our
    # tokens/s and the launch's gain down; the launch-off share, vLLM's
    # tokens/s, our TTFT and its ratio up; vLLM's TTFT down
    pct = {
        c: [
            directed(100 * x["default_over_vllm"], "{:.0f}", "down") + "%"
            for x in _pairs(c)
        ]
        for c in fd.CONCURRENCY
    }
    assert pct[8] == ["96%", "97%"] and pct[1] == ["97%", "97%"]
    assert sorted(pct[32]) == ["95%", "96%"]
    c1, c8, c32 = (_pairs(c) for c in fd.CONCURRENCY)

    def r(cells, key, way, fmt="{:.3f}"):
        return _two([directed(x[key], fmt, way) for x in cells], "{}")

    def tps(cells, n, way):
        return _two([directed(x[n]["mean"], "{:,.1f}", way) for x in cells], "{}")

    ttft = r(c1, "ttft_default_over_vllm", "up", "{:.2f}")
    assert (
        f"| **{pct[8][0]} and {pct[8][1]} of vLLM's tok/s at concurrency 8**, one "
        f"per order, which meets the roadmap's 90%; {pct[1][0]} at 1 and "
        f"{min(pct[32])} to {max(pct[32])} at 32; vLLM ahead with ranges apart in "
        "every cell. Later sessions measured these cells again under later "
        "defaults: with the captured prefill, 0.973 and 0.976 at 8 and 0.970 and "
        "0.965 at 32, vLLM still ahead with ranges apart "
        "([repeat](docs/ttft_repeat.md#2026-12-16-the-outcome)); concurrency 1 is "
        "the next row | vLLM `0.34.0`, same session; the same engine with the "
        f"fused attention launch off, {r(c8, 'unfused_over_vllm', 'up')} of vLLM at 8; "
        f"time to first token at concurrency 1 is {ttft} times vLLM's with the prefill eager; "
    ) in readme
    assert (
        f"Nanoserve serves {r(c1, 'default_over_vllm', 'down')} of vLLM's tokens per "
        f"second at concurrency 1 ({tps(c1, 'default', 'down')} against "
        f"{tps(c1, 'vllm', 'up')}), {r(c8, 'default_over_vllm', 'down')} at 8 "
        f"({tps(c8, 'default', 'down')} against {tps(c8, 'vllm', 'up')}) and "
        f"{r(c32, 'default_over_vllm', 'down')} at 32 ({tps(c32, 'default', 'down')} "
        f"against {tps(c32, 'vllm', 'up')})."
    ) in readme

    def gain(cells):
        return _two(
            [
                directed(100 * (x["default_over_unfused"] - 1), "{:.1f}", "down")
                for x in cells
            ],
            "{}%",
        )

    assert (
        f"With the launch off the engine serves {r(c1, 'unfused_over_vllm', 'up')} at "
        f"1, {r(c8, 'unfused_over_vllm', 'up')} at 8, and "
        f"{r(c32, 'unfused_over_vllm', 'up')} "
        f"at 32, so the launch is worth {gain(c1)} at concurrency 1, {gain(c8)} "
        f"at 8, and {gain(c32)} at 32, ranges apart in each order."
    ) in readme
    assert all(x["default_unfused_apart"] for x in c1 + c8 + c32)

    def ms(n, way):
        return _two([directed(x[n]["ttft_p50_ms"], "{:.1f}", way) for x in c1], "{}")

    assert (
        f"TTFT p50 at concurrency 1 is {ms('default', 'up')} ms against "
        f"{ms('vllm', 'down')}, "
        f"which is {ttft} times vLLM's against a target of {fd.TARGET_TTFT:.2f}"
    ) in readme
    # the launch's saving per token rounds down in README.md
    save1 = {directed(-x["tpot_delta_ms"], "{:.2f}", "down") for x in c1}
    rest = [-x["tpot_delta_ms"] for x in c8 + c32]
    lo, hi = fd.PRED_TPOT_DELTA_MS
    band = fd.PRED_TTFT_C1_OVER_VLLM
    assert len(save1) == 1
    assert (
        f"It expected the launch to save {-hi} to {-lo} ms a token at every "
        f"concurrency; it saved {min(save1)} ms at concurrency 1 and "
        f"{directed(min(rest), '{:.2f}', 'down')} to "
        f"{directed(max(rest), '{:.2f}', 'down')} at 8 and 32. It expected the TTFT "
        f"ratio between {band[0]:.2f} and {band[1]:.2f}."
    ) in readme
    arms = [x[n] for x in c1 + c8 + c32 for n in fd.ARMS]
    assert all(
        a["gpu"]["throttle_seen"] == ["sw_power_cap"]
        and a["gpu"]["runs_slowed"] == a["gpu"]["runs_sampled"] == fd.RUNS
        for a in arms
    )
    assert "The card sat at its power cap in every run of every server" in readme
    s = _summary()["session"]
    assert set(s["git"].values()) == {"fed90fd"} and set(s["vllm"].values()) == {
        "0.34.0"
    }
    assert (
        "on a Modal T4 (commit `fed90fd`, vLLM `0.34.0`) served the short prompts "
        "with the engine's defaults"
    ) in readme
    every = sorted(p for c in fd.CONCURRENCY for p in pct[c])
    assert (
        "On short prompts nanoserve trailed plain vLLM in every cell with the "
        f"engine's defaults as of 2026-12-14 ({every[0]} to {every[-1][:-1]}% of its "
        "tokens per second; 88% to 96% before the fused attention launch was one "
        "of them)."
    ) in readme
    assert "[summary](results/fused_default/summary.md)" in readme
    assert "(docs/fused_default.md#2026-12-14-the-outcome)" in readme
    assert "\n## 2026-12-14: the outcome\n" in DOC.read_text()


# --- 2026-12-14: a correction to the outcome ----------------------------------

OUTCOME_BYTES = 28646
OUTCOME_SHA256 = "69686f5312d07cdc613f368c323237dd9c6eadfb3eaff668be78e4d168f867fb"
OUTCOME_MERGED = "74897bc4ae94dcabc6c8e001bf6f27f0b67cf161"


def test_the_outcome_is_a_byte_prefix_too():
    """Merged as 74897bc (2026-12-14 14:12:57Z). The correction is appended;
    the outcome's own text is not edited."""
    raw = DOC.read_bytes()
    assert hashlib.sha256(raw[:OUTCOME_BYTES]).hexdigest() == OUTCOME_SHA256
    assert raw[OUTCOME_BYTES:].startswith(
        b"\n## 2026-12-14: a correction to the outcome, the CPU counts\n"
    )
    merged = subprocess.run(
        ["git", "show", f"{OUTCOME_MERGED}:docs/fused_default.md"],
        cwd=ROOT,
        capture_output=True,
    )
    assert merged.returncode == 0, merged.stderr
    assert merged.stdout == raw[:OUTCOME_BYTES]


def test_the_two_cpu_counts_are_different_measures():
    f = flat(DOC.read_bytes()[OUTCOME_BYTES:].decode())
    old = flat(DOC.read_bytes()[ADDENDUM_4_BYTES:OUTCOME_BYTES].decode())
    assert f"Written after the outcome merged (`{OUTCOME_MERGED[:7]}`)" in f
    # what the outcome said, quoted as it stands
    for said in (
        "reported 20 CPUs here and 4 on 2026-12-08",
        "the container's CPU count differed",
    ):
        assert said in old and f'"{said}"' in f
    assert (
        "The two numbers are different measures, and they do not show a "
        "different container:"
    ) in f
    assert "What the files do show as different between the two sessions:" in f
    assert (
        "The run section names 4 CPU cores and 16 GB, and no file of this "
        "session records how many cores the container was limited to."
    ) in f
    # the 4 is the nproc command, the 20 is os.cpu_count()
    plain = (ROOT / "scripts" / "t4_vllm_plain.py").read_text()
    assert "status --short | wc -l; nproc; " in plain and "cpu_count" not in plain
    # the session's own script, at the commit it ran (later commits record
    # the nproc command too)
    repro = git("show", f"{_load().REF}:scripts/repro_t4.py").stdout
    assert '"nproc": os.cpu_count(),' in repro
    assert not re.search(r"(?m)[\"; ]nproc[;\" ]", repro.replace('"nproc":', ""))
    then = j("results/plain_t4_session.json")
    now = j(f"{SESSION}/setup.result.json")
    assert (then["nproc"], now["nproc"]) == (4, 20)
    assert then["script"].startswith("scripts/t4_vllm_plain.py")
    assert (
        "The 4 is the `nproc` command, which `scripts/t4_vllm_plain.py` ran on "
        "2026-12-08."
    ) in f
    assert (
        "The 20 is `os.cpu_count()`, which `scripts/repro_t4.py` records in its "
        "setup file. This session did not run `nproc`."
    ) in f
    # by one measure both sessions report 20
    compare = (ROOT / "bench" / "compare.py").read_text()
    assert '"cores": _sysctl("hw.ncpu") or os.cpu_count(),' in compare
    old_env = [
        j(f"results/plain_t4_{w}_{o}.json")["environment"]
        for w in ("short", "shared", "parity")
        for o in fd.ORDERS
    ]
    new_env = [j(f"{SESSION}/short_fd_{o}.json")["environment"] for o in fd.ORDERS]
    assert len(old_env) == 6 and len(new_env) == 2
    assert {e["cores"] for e in old_env} == {e["cores"] for e in new_env} == {20}
    assert {e["date"][:10] for e in old_env} == {"2026-12-08"}
    assert (
        "both sessions report 20, in all six compare files of 2026-12-08 and in "
        "both of this session's"
    ) in f
    # the shape asked for, and where that is recorded
    assert "4 CPUs (T4C4)" in then["platform"]
    assert "4 CPU cores and 16 GB of memory (T4C4)" in flat(prediction())
    assert (
        "Both sessions were asked of Modal as the same shape, 4 CPU cores and 16 "
        "GB (T4C4). The 2026-12-08 session file names it. This session's request "
        "is in the spawn tool and the GPU ledger, both outside this repository, "
        "so no file here records it."
    ) in f
    assert not any("T4C4" in json.dumps(e) for e in new_env) and "T4C4" not in str(now)
    # what does differ
    mem = [{round(e["memory_gb"], 1) for e in es} for es in (old_env, new_env)]
    assert [len(m) for m in mem] == [1, 1]
    assert (
        f"the host's memory ({min(mem[0])} GB then, {min(mem[1])} GB now) and the "
        "driver (`620.70.06`, `620.70.10`). They ran on different machines."
    ) in f
    assert then["gpu"].endswith("620.70.06") and "620.70.10" in now["nvidia_smi"]
    # item 1 stands, and no verdict moves
    assert "No figure, verdict or row changes." in f
    assert "Item 1 stays a hit." in f and _summary()["predict"]["items"]["1"]["hit"]
    item1 = inspect.getsource(fd.valid)
    assert "cores" not in item1 and "nproc" not in item1 and "memory" not in item1
    assert "the host's shape is not in it" in f
    assert (
        "The CPU count is withdrawn as something the files point at. Why both "
        "servers' first token came sooner than on 2026-12-08 is still not "
        "measured."
    ) in f


# --- 2026-12-14: two labels in the correction ---------------------------------

CORRECTION_BYTES = 30244
CORRECTION_SHA256 = "93a8265cee880b259c3cf09a7a07eae1451d56480e49a740a891a278a914d3fc"
CORRECTION_MERGED = "181ae375ba87e97dfeaf1af0bc0453974ae2bf86"


def test_the_correction_is_a_byte_prefix_too():
    raw = DOC.read_bytes()
    assert hashlib.sha256(raw[:CORRECTION_BYTES]).hexdigest() == CORRECTION_SHA256
    assert raw[CORRECTION_BYTES:].startswith(
        b"\n## 2026-12-14: two labels in the correction, and what is recorded now\n"
    )
    merged = subprocess.run(
        ["git", "show", f"{CORRECTION_MERGED}:docs/fused_default.md"],
        cwd=ROOT,
        capture_output=True,
    )
    assert merged.returncode == 0, merged.stderr
    assert merged.stdout == raw[:CORRECTION_BYTES]


def test_the_two_labels_are_what_the_files_hold():
    f = flat(DOC.read_bytes()[CORRECTION_BYTES:].decode())
    corr = flat(DOC.read_bytes()[OUTCOME_BYTES:CORRECTION_BYTES].decode())
    assert f"Written after the correction merged (`{CORRECTION_MERGED[:7]}`)" in f
    assert "No figure, verdict or row changes." in f
    then = j("results/plain_t4_session.json")
    assert "4 CPUs (T4C4)" in then["platform"]
    assert "16" not in json.dumps(then.get("platform"))
    assert '"The 2026-12-08 session file names it"' in f
    assert "The 2026-12-08 session file names it." in corr
    assert (
        'That file says "4 CPUs (T4C4)"; the 16 GB is in this doc\'s run section, '
        "not in that file."
    ) in f
    assert "4 CPU cores and 16 GB of memory (T4C4)" in flat(prediction())
    assert '"They ran on different machines" is inference' in f
    assert "They ran on different machines." in corr
    assert "No file records a machine." in f
    repro = (ROOT / "scripts" / "repro_t4.py").read_text()
    assert '"nproc": os.cpu_count(),' in repro
    assert '"nproc_cmd": out("nproc"),' in repro
    assert (
        "records what the `nproc` command prints (`nproc_cmd`) next to "
        "`os.cpu_count()` (`nproc`)"
    ) in f
