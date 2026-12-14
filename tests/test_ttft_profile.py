"""The TTFT profile session's wrapper (scripts/t4_ttft_profile.py): it runs
the code at its pin, and only the profile."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "t4_ttft_profile", ROOT / "scripts" / "t4_ttft_profile.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def test_the_pin_is_an_ancestor_with_the_profile_code():
    w = _load()
    assert len(w.REF) == 12
    assert git("merge-base", "--is-ancestor", w.REF, "HEAD").returncode == 0
    for f in ("bench/ttft_spans.py", "scripts/repro_t4.py", "server/service.py"):
        assert git("cat-file", "-e", f"{w.REF}:{f}").returncode == 0, f
    repro = git("show", f"{w.REF}:scripts/repro_t4.py").stdout
    assert 'if "ttft_prof" in PARTS:' in repro
    assert '"nproc_cmd": out("nproc"),' in repro


def test_the_code_the_session_runs_is_the_code_at_the_pin():
    """Nothing the session runs changed after the pin (until a later
    session's wrapper pins something newer)."""
    w = _load()
    ran = ("bench/", "server/", "scripts/repro_t4.py", "scripts/vllm_stepprof.py")
    # up to the commit that added the session's results; the captured
    # prefill's default (docs/gprefill_default.md) changes code after it
    changed = git("diff", "--name-only", w.REF, RESULTS, "--", *ran).stdout.split()
    # added after the session ran, to read its files; it runs nothing on the GPU
    assert changed in ([], ["bench/ttft_profile_summary.py"]), changed


RESULTS = "24bb370f85726849ff54774ece84c6784809ead0"


def test_the_wrapper_runs_setup_then_the_profile_only():
    w = _load()
    assert w.PARTS == "ttft_prof"
    assert w.MODEL == "Qwen/Qwen2.5-1.5B-Instruct"
    src = (ROOT / "scripts" / "t4_ttft_profile.py").read_text()
    assert 'full.pop("NANOSERVE_FUSED_ATTN", None)' in src
    assert '{"NANOSERVE_PARTS": "setup"}' in src


def test_the_doc_names_the_arms_the_bench_runs():
    from bench import ttft_spans as ts

    spec = importlib.util.spec_from_file_location(
        "repro_t4", ROOT / "scripts" / "repro_t4.py"
    )
    repro = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(repro)
    doc = (ROOT / "docs" / "ttft_profile.md").read_text()
    assert "It scores nothing." in doc
    assert sorted(repro.TTFT_ARMS.split()) == sorted(ts.ARMS)
    assert "NANOSERVE_GRAPH_PREFILL=1" in doc


def _repro():
    spec = importlib.util.spec_from_file_location(
        "repro_t4", ROOT / "scripts" / "repro_t4.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_part_runs_both_orders_then_the_step_profiles():
    r = _repro()
    steps = r.ttft_prof_steps()
    names = [s[0] for s in steps]
    assert names == [
        "ttft_spans_a", "ttft_spans_b", None,
        "stepprof_b1_f0_a", "stepprof_b1_f1_a", "stepprof_b1_f1_b", "stepprof_b1_f0_b",
        "vllm_b1_cache_on", "vllm_b1_cache_off",
        "admitprof_b1", "admitprof_b1_gprefill",
    ]  # fmt: skip
    by = {s[0]: s for s in steps}
    arms = r.TTFT_ARMS.split()

    def arms_of(cmd):
        return cmd.split("--arms ")[1].split(" --")[0].split()

    assert arms_of(by["ttft_spans_a"][1]) == arms
    assert arms_of(by["ttft_spans_b"][1]) == arms[::-1]
    for o in "ab":
        cmd = by[f"ttft_spans_{o}"][1]
        assert f"--engine {r.COMPILED} " in cmd and f"--model {r.MODEL} " in cmd
        assert f"--out-dir {r.OUT}/ttft_spans_{o}" in cmd
        assert f"--vllm-python {r.VLLM}/bin/python" in cmd
        assert by[f"ttft_spans_{o}"][3] == 2700
    assert "ttft_spans_a" in by[None][1] and "ttft_spans_b" in by[None][1]
    flags = [
        by[n][2]["NANOSERVE_FUSED_ATTN"] for n in names if n and "stepprof_b1" in n
    ]
    assert flags == ["0", "1", "1", "0"]
    # the captured prefill off where the session ran it off, now that it is
    # the graphed engines' default (docs/gprefill_default.md)
    eager = {"NANOSERVE_GRAPH_PREFILL": "0"}
    for n in names:
        if n and n.startswith("stepprof_b1"):
            assert by[n][2]["NANOSERVE_GRAPH_PREFILL"] == "0" and len(by[n][2]) == 2
    for n in names:
        if n and n.startswith("stepprof_b1"):
            assert f"--engines {r.COMPILED} --batches 1 8 --ctx 80" in by[n][1]
    assert "--no-prefix-caching" not in by["vllm_b1_cache_on"][1]
    assert by["vllm_b1_cache_off"][1].endswith(
        f"--no-prefix-caching --out {r.OUT}/vllm_b1_cache_off.json"
    )
    assert by["admitprof_b1"][2] == eager
    assert by["admitprof_b1_gprefill"][2] == {"NANOSERVE_GRAPH_PREFILL": "1"}
    for n in ("admitprof_b1", "admitprof_b1_gprefill"):
        assert "--batches 1 " in by[n][1] and f"--engine {r.COMPILED} " in by[n][1]


def test_vllms_first_token_is_the_short_generates_median_and_its_kernels():
    spec = importlib.util.spec_from_file_location(
        "vllm_stepprof", ROOT / "scripts" / "vllm_stepprof.py"
    )
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    ks = {"gemm": (3000.0, 10), "attn": (1000.0, 4), "rms": (500.0, 20)}
    f = v.first_token_fields([0.030, 0.020, 0.025], ks, 2)
    assert f["first_token_ms"] == 25.0
    assert (f["first_token_ms_min"], f["first_token_ms_max"]) == (20.0, 30.0)
    assert f["first_token_gpu_busy_ms"] == 4.5
    assert f["first_token_kernel_calls"] == 34
    assert [k["kernel"] for k in f["first_token_top_kernels"]] == ["gemm", "attn"]
    src = (ROOT / "scripts" / "vllm_stepprof.py").read_text()
    assert "**first_token_fields(short, ks, args.rows)," in src


# --- 2026-12-14: the session's files and what the doc says of them -------------

METHOD_BYTES = 2821
METHOD_SHA256 = "81abd7bf4a508d116860a69c2535ab7a178ff2f24d60e9195a3ad4f6387b6886"
SESSION = ROOT / "results" / "ttft_profile" / "session"
BREAKDOWN = ROOT / "results" / "ttft_profile" / "breakdown.json"


def _bd():
    return json.loads(BREAKDOWN.read_text())


def _found():
    raw = (ROOT / "docs" / "ttft_profile.md").read_bytes()
    return " ".join(raw[METHOD_BYTES:].decode().split())


def test_the_method_is_a_byte_prefix_of_the_doc():
    raw = (ROOT / "docs" / "ttft_profile.md").read_bytes()
    assert hashlib.sha256(raw[:METHOD_BYTES]).hexdigest() == METHOD_SHA256
    main = git("show", "799d1b4707434b9f8c54cc6953875e47d3043507:docs/ttft_profile.md")
    assert main.returncode == 0 and main.stdout.encode() == raw[:METHOD_BYTES]
    assert raw[METHOD_BYTES:].startswith(b"\n## 2026-12-14: what the session found\n")


def test_the_breakdown_is_the_summary_of_the_session_files():
    from bench import ttft_profile_summary as tps

    assert tps.summarize(str(SESSION)) == _bd()


def test_the_session_ran_the_pin_and_every_part_returned_0():
    s = _bd()["session"]
    assert s["sha"].startswith(_load_pin_at_main())
    assert set(s["rc"].values()) == {0} and len(s["rc"]) == 10
    assert (s["nproc_cmd"], s["nproc"]) == ("4", 20)
    assert s["gpu"].startswith("Tesla T4, 15360 MiB")
    t = _bd()["ttft_c1_short"]
    for arm, by in t.items():
        for row in by.values():
            assert row["requests"] == 32 and row["errors"] == 0
            if arm.startswith("nanoserve"):
                assert (row["joined"], row["out_of_order"]) == (32, 0)
            else:
                assert row["engine_n"]["ttft"] == 32


def _load_pin_at_main():
    src = git(
        "show", "799d1b4707434b9f8c54cc6953875e47d3043507:scripts/t4_ttft_profile.py"
    )
    return re.search(r'^REF = "([0-9a-f]+)"$', src.stdout, re.M).group(1)


def test_every_figure_in_the_findings_is_the_breakdowns():
    d, f = _bd(), _found()
    t, a = d["ttft_c1_short"], d["admission_b1_23_tokens"]
    A, B = "ttft_spans_a", "ttft_spans_b"

    def two(arm, key="ttft_ms_p50"):
        return f"{t[arm][A][key]:.2f} and {t[arm][B][key]:.2f}"

    assert f"`nanoserve_default` {two('nanoserve_default')} ms, vLLM {two('vllm')}" in f
    r = t["nanoserve_default"]
    assert (
        f"{r[A]['ratio_to_vllm_p50']:.2f} and {r[B]['ratio_to_vllm_p50']:.2f} times"
        in f
    )
    legs = r[A]["legs_ms_p50"]
    assert f"is {legs['prefill']:.2f} of {legs['total']:.2f} ms" in f
    assert f"waits for, is {legs['kv_write']:.2f}." in f
    rest = sum(
        legs[k]
        for k in ("request", "submit", "queue", "deliver", "handler", "response")
    )
    assert f"come to {rest:.2f} ms together" in f
    e, g = a["admitprof_b1"], a["admitprof_b1_gprefill"]
    assert (
        f"takes {e['admit_ms_median']:.2f} ms, of which the GPU is busy {e['gpu_busy_ms']:.2f}"
        in f
    )
    assert f"({int(e['kernels_per_admit']):,} kernels, GEMMs {e['gemm_ms']:.2f})" in f
    assert (
        f"graphs: {g['admit_ms_median']:.2f} ms, the GPU busy {g['gpu_busy_ms']:.2f}"
        in f
    )
    v = t["vllm"]
    for k in ("ttft", "prefill", "queue"):
        assert (
            f"{v[A]['engine_means_ms'][k]:.2f} and {v[B]['engine_means_ms'][k]:.2f}"
            in f
        )
    assert (
        f"{v[A]['outside_frontend_ms_mean']:.2f} and {v[B]['outside_frontend_ms_mean']:.2f} ms"
        in f
    )
    eng = d["vllm_engine_first_token"]["cache_on_B1_ctx20"]["first_token_ms"]
    assert f"its first token takes {eng:.2f} ms" in f
    assert f"nanoserve's on, {two('nanoserve_prefix_default')} ms" in f
    assert f"vLLM's off, {two('vllm_nopc')}." in f
    gp = t["nanoserve_default_gprefill"]
    assert f"took {two('nanoserve_default_gprefill')} ms" in f
    assert (
        f"{gp[A]['ratio_to_vllm_p50']:.2f} and {gp[B]['ratio_to_vllm_p50']:.2f} times vLLM's in the same order"
        in f
    )
    assert (
        f"prefill leg was {gp[A]['legs_ms_p50']['prefill']:.2f} and "
        f"{gp[B]['legs_ms_p50']['prefill']:.2f} ms, its KV write "
        f"{gp[A]['legs_ms_p50']['kv_write']:.2f} and {gp[B]['legs_ms_p50']['kv_write']:.2f}"
    ) in f
    s = d["decode_step_ctx80"]
    assert (
        f"is {s['B1']['fused_0']['gpu_busy_ms_per_step']:.2f} ms with the fused launch off"
        in f
    )
    assert f"{s['B1']['gemm_share_unfused'] * 100:.0f}% of it GEMMs" in f
    assert f"takes {s['B1']['fused_saves_gpu_ms_per_step']:.2f} ms off it" in f
    assert (
        f"it takes {s['B8']['fused_saves_gpu_ms_per_step']:.2f} ms off "
        f"{s['B8']['fused_0']['gpu_busy_ms_per_step']:.2f}"
    ) in f
    assert "It is not a result" in f


# --- 2026-12-14: two corrections to the findings -------------------------------

FINDINGS_BYTES = 5460
FINDINGS_SHA256 = "b5c206c3d56d11cbb25347d678d01b1d87c6632eebaa033c43d5e9cabf6c844d"


def test_the_findings_are_a_byte_prefix_of_the_corrected_doc():
    raw = (ROOT / "docs" / "ttft_profile.md").read_bytes()
    assert hashlib.sha256(raw[:FINDINGS_BYTES]).hexdigest() == FINDINGS_SHA256
    main = git("show", "053c248b3d6e8038221e84eb966967642e391ea2:docs/ttft_profile.md")
    assert main.returncode == 0 and main.stdout.encode() == raw[:FINDINGS_BYTES]
    assert raw[FINDINGS_BYTES:].startswith(
        b"\n## 2026-12-14: two corrections to the findings\n"
    )


def _raw(*p):
    return json.loads(SESSION.joinpath(*p).read_text())


def test_each_nanoserve_arms_summary_is_its_rows():
    import statistics

    for order in ("ttft_spans_a", "ttft_spans_b"):
        for arm in (
            "nanoserve_default",
            "nanoserve_default_gprefill",
            "nanoserve_prefix_default",
        ):
            r = _raw(order, f"{arm}.json")
            ttft = [
                (x["client"]["first"] - x["client"]["send"]) * 1e3 for x in r["rows"]
            ]
            assert r["summary"]["ttft_ms_p50"] == pytest.approx(statistics.median(ttft))
            legs = [x["legs"] for x in r["rows"]]
            for k, v in r["summary"]["legs_ms_p50"].items():
                assert v == pytest.approx(statistics.median(x[k] for x in legs))


def test_the_corrections_are_the_raw_files():
    import statistics

    c = " ".join(
        (ROOT / "docs" / "ttft_profile.md")
        .read_bytes()[FINDINGS_BYTES:]
        .decode()
        .split()
    )
    vb, va = _raw("ttft_spans_b", "vllm.json"), _raw("ttft_spans_a", "vllm.json")
    assert f"order B is {vb['vllm_means']['ttft']['mean_ms']:.2f} ms, not 24.77" in c
    t = [(x["client"]["first"] - x["client"]["send"]) * 1e3 for x in va["rows"]]
    out = statistics.fmean(t) - va["vllm_means"]["ttft"]["mean_ms"]
    assert f"frontend in order A {out:.2f}, not 1.86" in c
    g = _raw("admitprof_b1_gprefill.json")
    miss = next(s for s in g["split"] if s["path"] == "miss" and s["B"] == 1)
    assert f"captured admission {miss['gpu_busy_ms']:.2f}, not 21.45" in c
    legs = _raw("ttft_spans_a", "nanoserve_default.json")["summary"]["legs_ms_p50"]
    rest = sum(
        legs[k]
        for k in ("request", "submit", "queue", "deliver", "handler", "response")
    )
    assert f"the six small legs {rest:.2f} ms, not 1.68" in c
    assert (
        f"come to {rest + legs['prefill'] + legs['kv_write']:.2f}, not the {legs['total']:.2f} total"
        in c
    )
    bd = _bd()["ttft_c1_short"]
    p = [
        bd["nanoserve_prefix_default"][o]["ttft_ms_p50"]
        - bd["nanoserve_default"][o]["ttft_ms_p50"]
        for o in ("ttft_spans_a", "ttft_spans_b")
    ]
    v = [
        bd["vllm_nopc"][o]["ttft_ms_p50"] - bd["vllm"][o]["ttft_ms_p50"]
        for o in ("ttft_spans_a", "ttft_spans_b")
    ]
    assert (
        "cache on moved its p50 by {:+.2f} and {:+.2f} ms".format(*p).replace("-", "−")
        in c
    )
    assert "off by {:+.2f} and {:+.2f} ms".format(*v).replace("-", "−") in c
    spread = max(
        abs(r["ttft_spans_a"]["ttft_ms_p50"] - r["ttft_spans_b"]["ttft_ms_p50"])
        for r in bd.values()
    )
    assert f"inside the {spread:.2f} ms between the two orders" in c
    e = _bd()["vllm_engine_first_token"]
    assert (
        f"{e['cache_on_B1_ctx80']['first_token_ms']:.2f} ms with the cache on against "
        f"{e['cache_off_B1_ctx80']['first_token_ms']:.2f} off at batch 1, and "
        f"{e['cache_on_B8_ctx80']['first_token_ms']:.2f} against "
        f"{e['cache_off_B8_ctx80']['first_token_ms']:.2f} at batch 8"
    ) in c


# --- 2026-12-14: a correction to the corrections -------------------------------

CORRECTIONS_BYTES = 6615
CORRECTIONS_SHA256 = "eaa03528843649e769c4e2790bf2105b09bac97624816f0997463e23ca880b5a"


def test_the_prompt_lengths_are_the_arm_files():
    raw = (ROOT / "docs" / "ttft_profile.md").read_bytes()
    assert hashlib.sha256(raw[:CORRECTIONS_BYTES]).hexdigest() == CORRECTIONS_SHA256
    tail = " ".join(raw[CORRECTIONS_BYTES:].decode().split())
    assert tail.startswith("## 2026-12-14: a correction to the corrections")
    files = sorted(SESSION.glob("ttft_spans_*/*.json"))
    assert len(files) == 10
    lengths = {
        r["client"]["prompt_tokens"]
        for f in files
        for r in json.loads(f.read_text())["rows"]
    }
    words = ", ".join(str(n) for n in sorted(lengths)[:-1]) + f" and {max(lengths)}"
    assert f"In all ten arm files they are {words} tokens" in tail
