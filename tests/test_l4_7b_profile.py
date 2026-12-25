"""The L4 7B profiling run (scripts/l4_7b_profile.py, docs/l4_7b_gap.md) and
what it relies on: shared-prefix attention cases, the micro bench at another
shape, bench.stepprof and scripts/vllm_stepprof.py over several contexts,
vLLM's prefix cache switch, and the repro script's profiling parts."""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import subprocess
import sys
import time
import types

import pytest
import torch

from bench import fused_attn_bench as fab
from bench import stepprof
from server.kernels import fused_rope_attention as fra
from server.kernels.paged_runtime import PagedKV, gather_sdpa_fallback

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- shared-prefix cases ----------------------------------------------------


def _old_tables(B, lens_before, seed, bs=fab.BS):
    """make_case's block tables as they were before the shared option."""
    g = torch.Generator().manual_seed(seed)
    need = [(L + 1 + bs - 1) // bs for L in lens_before]
    nb = sum(need) + 3
    perm = torch.randperm(nb, generator=g)
    tables = torch.randint(0, nb, (B, max(need) + 1), generator=g)
    i = 0
    for b, n in enumerate(need):
        tables[b, :n] = perm[i : i + n]
        i += n
    return tables


@pytest.mark.parametrize("lens", [[0, 15, 16, 37], [5, 300, 1000]])
def test_unshared_cases_are_the_ones_every_earlier_run_used(lens):
    c = fab.make_case(len(lens), 4, 2, 64, lens, seed=11)
    assert torch.equal(c["tables"], _old_tables(len(lens), lens, seed=11))


def test_shared_rows_hold_the_same_prefix_blocks_and_their_own_rest():
    lens, shared = [40, 47, 70], 32
    c = fab.make_case(3, 4, 2, 64, lens, seed=3, shared=shared)
    t, ns = c["tables"], shared // fab.BS
    assert all(torch.equal(t[b, :ns], t[0, :ns]) for b in range(3))
    own = [set(t[b, ns : (L + fab.BS) // fab.BS].tolist()) for b, L in enumerate(lens)]
    prefix = set(t[0, :ns].tolist())
    assert all(not (o & prefix) for o in own)
    assert not (own[0] & own[1]) and not (own[1] & own[2]) and not (own[0] & own[2])
    # the new token lands in the row's own block, never in the shared prefix
    blocks = (c["slots"] // fab.BS).tolist()
    assert all(blk not in prefix for blk in blocks)
    with pytest.raises(AssertionError, match="shorter than the prefix"):
        fab.make_case(2, 4, 2, 64, [10, 40], shared=32)


def test_attention_over_a_shared_prefix_matches_the_reference():
    # the fallback path the GPU kernels are checked against, on shared blocks
    c = fab.make_case(3, 8, 2, 64, [33, 40, 63], seed=5, shared=32)
    ref, cc = fab.reference(c)
    k, v = c["k_pool"].clone(), c["v_pool"].clone()
    qr = fra.unfused_rope_kv(
        c["q"], c["k"], c["v"], c["cos"], c["sin"], k, v, c["slots"]
    )
    h = PagedKV(k, v, c["tables"], c["lens"] + 1, fab.BS, int(c["lens"].max()) + 1)
    out = gather_sdpa_fallback(qr[:, :, None, :], h, scale=64**-0.5)[:, :, 0, :]
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


# --- micro bench helpers -----------------------------------------------------


def test_shapes_and_variants():
    assert fab.parse_shape("7b") == (28, 4, 128)
    assert fab.parse_shape("1.5b") == (fab.H, fab.HKV, fab.D)
    assert fab.parse_shape("16,4,64") == (16, 4, 64)
    with pytest.raises(AssertionError):
        fab.parse_shape("10,4,64")
    assert fab.micro_kinds([4]) == ("unfused", "fused", "fused_gqa", "attn_only")
    assert fab.micro_kinds([8, 4]) == (
        "unfused", "fused", "fused_w8", "fused_gqa", "attn_only",
    )  # fmt: skip


def test_micro_cells_leave_out_rows_shorter_than_the_prefix():
    a = argparse.Namespace(shared=[0, 320], ctx=[80, 396], batches=[8, 32])
    assert fab.micro_cells(a) == [
        (0, 80, 8), (0, 80, 32), (0, 396, 8), (0, 396, 32),
        (320, 396, 8), (320, 396, 32),
    ]  # fmt: skip


def test_unique_kv_bytes_counts_the_prefix_once():
    per_tok = fab.LAYERS * 4 * 128 * 2 * 2  # the 7B's K and V, 28 layers, fp16
    assert per_tok == 57_344
    assert fab.unique_kv_bytes(32, 396, 0, 4, 128) == 32 * 396 * per_tok
    assert fab.unique_kv_bytes(32, 396, 320, 4, 128) == (320 + 32 * 76) * per_tok
    # a prefix is counted in whole blocks
    assert fab.unique_kv_bytes(2, 40, 20, 4, 128) == (16 + 2 * 24) * per_tok


def test_micro_cli_takes_shape_shared_and_warps(monkeypatch):
    seen = {}
    monkeypatch.setattr(fab.torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(
        fab.__dict__, "micro", lambda a, **k: seen.update(vars(a)) or {}
    )

    def stop(*a, **k):
        raise SystemExit(0)

    # the record is built after the mode returns; stop there
    monkeypatch.setattr(fab.torch.cuda, "get_device_name", stop)
    with pytest.raises(SystemExit):
        fab.main(
            ["micro", "--shape", "7b", "--ctx", "80", "396", "--shared", "0", "320"]
            + ["--warps", "4", "8"]
        )
    assert seen["shape"] == "7b" and seen["ctx"] == [80, 396]
    assert seen["shared"] == [0, 320] and seen["warps"] == [4, 8]


# --- step profilers over several contexts ------------------------------------


def test_fox_is_long_enough_and_starts_like_the_old_prompt():
    old = (
        "The quick brown fox jumps over the lazy dog and keeps on running through "
        "the field. " * 20
    )
    assert stepprof.FOX.startswith(old)
    assert _load("vllm_stepprof").TEXT == stepprof.FOX
    # about 17 tokens a sentence on Qwen's tokenizer; 30 of them clear 396
    assert stepprof.FOX.count("field.") == 30


def test_summarize_keeps_contexts_apart():
    rs = [
        {"engine": "e", "B": 32, "variant": "off", "ctx_tokens": c, "step_ms_mean": m}
        for c, m in ((80, 1.0), (80, 3.0), (396, 10.0))
    ]
    out = stepprof.summarize(rs)
    by = {r["ctx_tokens"]: r for r in out}
    assert by[80]["step_ms_mean"]["mean"] == 2.0 and by[80]["repeats"] == 2
    assert by[396]["step_ms_mean"]["mean"] == 10.0


def test_stepprof_main_profiles_every_context_with_one_model_load(
    monkeypatch, tmp_path
):
    loads, calls = [], []

    class Runner:
        device, dtype = "cpu", torch.float32

        def __init__(self, *a, **k):
            loads.append(a)

        def warmup(self):
            pass

        def encode(self, text):
            return list(range(len(text.split())))

    monkeypatch.setattr("server.model.ModelRunner", Runner)

    class Ctx:
        def __init__(self, *a):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *e):
            pass

    monkeypatch.setattr(stepprof, "fused_attention", Ctx)
    handle = types.SimpleNamespace(report=lambda: {}, undo=lambda: None)
    monkeypatch.setattr("server.decode_gemm.apply", lambda *a, **k: handle)
    monkeypatch.setattr(stepprof, "environment", lambda *a: {})

    def prof(runner, kind, B, prompt_ids, *a):
        calls.append((len(prompt_ids), B))
        return {
            "engine": kind, "B": B, "ctx_tokens": len(prompt_ids), "step_ms_mean": 1.0,
            "tok_s": 1.0, "phases_ms": dict.fromkeys(stepprof.PHASES, 0.0),
            "other_ms": 0.0, "cpu_ms_per_step": 0.0, "aten_calls_per_step": 0,
        }  # fmt: skip

    monkeypatch.setattr(stepprof, "profile_batch", prof)
    monkeypatch.setattr(stepprof, "render_table", lambda r: "")
    monkeypatch.setattr(stepprof, "render_top", lambda r: "")
    out = tmp_path / "p.json"
    argv = ["--device", "cpu", "--batches", "8", "32", "--ctx", "80", "396"]
    assert stepprof.main(argv + ["--out", str(out)]) == 0
    assert len(loads) == 1
    assert calls == [(80, 8), (80, 32), (396, 8), (396, 32)]
    rec = json.loads(out.read_text())
    assert sorted((r["ctx_tokens"], r["B"]) for r in rec["summary"]) == sorted(calls)
    with pytest.raises(SystemExit, match="longer than the prompt"):
        stepprof.main(["--device", "cpu", "--ctx", "100000", "--out", str(out)])


def test_vllm_stepprof_turns_the_prefix_cache_off_on_request(monkeypatch):
    v = _load("vllm_stepprof")
    seen = []

    class Stop(Exception):
        pass

    def llm(**kw):
        seen.append(kw)
        raise Stop

    fake = types.ModuleType("vllm")
    fake.LLM, fake.SamplingParams, fake.__version__ = llm, object, "0"
    monkeypatch.setitem(sys.modules, "vllm", fake)
    for flag in ([], ["--no-prefix-caching"]):
        with pytest.raises(Stop):
            v.main(["--batches", "8", "32", "--ctx", "80", "396", *flag])
    assert "enable_prefix_caching" not in seen[0]
    assert seen[1]["enable_prefix_caching"] is False
    assert seen[0]["max_num_seqs"] == 32


# --- the repro parts and the wrapper ------------------------------------------


def test_repro_runs_the_profiling_parts_as_the_doc_says(tmp_path):
    code = f"""
import importlib.util, json, sys
s = importlib.util.spec_from_file_location('r', {str(ROOT / "scripts" / "repro_t4.py")!r})
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
calls, shells = [], []
m.shutil.which = lambda name: "/usr/bin/" + name
m.sh = lambda cmd, *a, **k: shells.append([cmd, k.get("env") or {{}}, a[0] if a else None]) or 0
m.compare = lambda *a: calls.append(a) or 0
m.cleanup = lambda: None
assert m.main() == 0
print(json.dumps({{"calls": calls, "shells": shells}}))
"""
    env = {
        "NANOSERVE_MODEL": "Qwen/Qwen2.5-7B-Instruct",
        "NANOSERVE_ATTN_SHAPE": "7b",
        "NANOSERVE_PARTS": _load("l4_7b_profile").PARTS,
        "NANOSERVE_OUT": str(tmp_path / "out"),
        "PATH": "/usr/bin:/bin",
    }
    got = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert got.returncode == 0, got.stderr
    res = json.loads(got.stdout.strip().splitlines()[-1])
    gqa = {"NANOSERVE_GRAPH_PREFILL": "1", "NANOSERVE_FUSED_ATTN": "2"}
    shared = "--workload shared-prefix --concurrency 8 32 --runs 3"
    assert [tuple(c) for c in res["calls"]] == [
        (
            "headline_gqa_vllm_first", "vllm nanoserve_prefix",
            "paged_fused_graph_compiled", shared, gqa,
        )
    ]  # fmt: skip
    cmds = [(c, e) for c, e, _ in res["shells"] if "tee " in c]
    # every profiling command runs under its own cap
    assert [cap for c, _, cap in res["shells"] if "tee " in c] == [1200] * 5
    assert len(cmds) == 5
    micro, f1, f2, von, voff = cmds
    assert "bench.fused_attn_bench micro --shape 7b --ctx 80 396" in micro[0]
    assert "--shared 0 320 --batches 8 32 --warps 4 8" in micro[0]
    for (c, e), flag in ((f1, "1"), (f2, "2")):
        assert "bench.stepprof --model Qwen/Qwen2.5-7B-Instruct" in c
        assert "--engines paged_fused_graph_compiled --batches 8 32 --ctx 80 396" in c
        assert e == {"NANOSERVE_GRAPH_PREFILL": "1", "NANOSERVE_FUSED_ATTN": flag}
        assert f"stepprof_f{flag}.json" in c
    assert "venv-vllm/bin/python scripts/vllm_stepprof.py" in von[0]
    assert "--batches 8 32 --ctx 80 396 --out" in von[0]
    assert "--no-prefix-caching" not in von[0] and "--no-prefix-caching" in voff[0]
    out = tmp_path / "out"
    for name in ("attn_micro", "stepprof_f1", "stepprof_f2", "stepprof_vllm_cache_on"):
        assert json.loads((out / f"{name}.result.json").read_text())["rc"] == 0


def test_profile_contexts_are_the_workloads_mean_decode_contexts():
    r = _load("repro_t4")
    short, shared = (int(x) for x in r.PROFILE_CTX.split())
    runs = ROOT / "results" / "one_gpu_7b"

    def mean_prompt(name):
        d = json.loads((runs / f"{name}_vllm_first.json").read_text())
        s = [
            x["prompt_tokens"]
            for c in d["cells"]
            for r_ in c["runs"]
            for x in r_["samples"]
        ]
        return sum(s) / len(s), d["args"]["max_tokens"]

    for ctx, name in ((short, "short_fused"), (shared, "headline_fused")):
        p, gen = mean_prompt(name)
        assert abs(ctx - (p + gen / 2)) < 1, (name, p, gen)


def test_wrapper_runs_setup_then_the_profiling_parts(monkeypatch, tmp_path):
    w = _load("l4_7b_profile")
    assert (
        w.MODEL == "Qwen/Qwen2.5-7B-Instruct" and w.ENV["NANOSERVE_ATTN_SHAPE"] == "7b"
    )
    assert w.OUT.startswith("/content/") and w._is_sha(w.REF)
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
        w.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout="a" * 40)
    )
    assert w.main() == 0
    cmds = [c for c, _ in calls]
    assert ["git", "checkout", "-q", w.REF] in cmds
    repro = [e for c, e in calls if c[-1].endswith("scripts/repro_t4.py")]
    assert [e["NANOSERVE_PARTS"] for e in repro] == ["setup", w.PARTS]
    assert all(e["NANOSERVE_SHA"] == "a" * 40 for e in repro)
    doc = (ROOT / "docs" / "l4_7b_gap.md").read_text()
    assert f"`{w.PARTS}`" in doc


def test_wrapper_ref_is_a_commit_in_this_history():
    w = _load("l4_7b_profile")

    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)

    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")
    assert git("cat-file", "-e", f"{w.REF}^{{commit}}").returncode == 0
    assert git("merge-base", "--is-ancestor", w.REF, "HEAD").returncode == 0


# --- the run paths that only execute on the GPU --------------------------------


def test_the_warps_variant_runs_the_per_head_kernel_at_those_warps(monkeypatch):
    seen = []
    monkeypatch.setattr(
        fab,
        "fused",
        lambda c, S, grouped=False, num_warps=4: seen.append((S, grouped, num_warps)),
    )
    fab._variant("fused_w8", 1)([{}, {}])
    fab._variant("fused", 1)([{}])
    fab._variant("fused_gqa", 1)([{}])
    assert seen == [(1, False, 8), (1, False, 8), (1, False, 4), (1, True, 4)]


def test_micro_layers_share_the_prefix_blocks_when_asked():
    shape = (4, 2, 16)  # small heads, the same table logic
    shared = fab._layers(2, 396, 0, shape=shape, shared=320, device="cpu")
    alone = fab._layers(2, 396, 0, shape=shape, device="cpu")
    assert len(shared) == fab.LAYERS
    for c in shared:
        t = c["tables"]
        assert torch.equal(t[0, :20], t[1, :20])  # 320 tokens = 20 blocks
        assert not set(t[0, 20:25].tolist()) & set(t[1, 20:25].tolist())
        assert torch.equal(c["lens1"], c["lens"] + 1)
        assert c["q"].shape == (2, 4, 16) and c["k_pool"].shape[1:] == (2, 16)
    for c in alone:
        assert not torch.equal(c["tables"][0, :20], c["tables"][1, :20])


def test_vllm_stepprof_sends_each_contexts_prompt_and_records_the_cache(
    monkeypatch, tmp_path
):
    v = _load("vllm_stepprof")
    sent = []

    class Tok:
        def encode(self, text):
            return list(range(len(text.split())))

    class LLM:
        def __init__(self, **kw):
            pass

        def get_tokenizer(self):
            return Tok()

        def generate(self, prompts, sp, use_tqdm=False):
            sent.append((len(prompts), {len(p["prompt_token_ids"]) for p in prompts}))
            # longer generations take longer, so the step time is never zero
            time.sleep(0.002 * sp.max_tokens)
            out = types.SimpleNamespace(token_ids=[0] * sp.max_tokens)
            return [types.SimpleNamespace(outputs=[out]) for _ in prompts]

    class SP:
        def __init__(self, max_tokens, **k):
            self.max_tokens = max_tokens

    fake = types.ModuleType("vllm")
    fake.LLM, fake.SamplingParams, fake.__version__ = LLM, SP, "0"
    monkeypatch.setitem(sys.modules, "vllm", fake)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: "fake")

    class Prof:
        def __init__(self, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *e):
            pass

    monkeypatch.setattr(torch.profiler, "profile", Prof)
    monkeypatch.setattr(v, "kernel_times", lambda p: {})
    for flag, cache in (([], True), (["--no-prefix-caching"], False)):
        sent.clear()
        out = tmp_path / f"v{cache}.json"
        argv = ["--batches", "8", "--ctx", "80", "396", "--steps", "2", "--reps", "1"]
        assert v.main(argv + flag + ["--out", str(out)]) == 0
        rec = json.loads(out.read_text())
        assert rec["environment"]["prefix_caching"] is cache
        assert rec["environment"]["ctx_tokens"] == [80, 396]
        assert [r["ctx_tokens"] for r in rec["results"]] == [80, 396]
        # every generate call at a context sends that context's prompt
        lens = [next(iter(s)) for _, s in sent]
        assert all(len(s) == 1 for _, s in sent)
        half = len(lens) // 2
        assert set(lens[:half]) == {80} and set(lens[half:]) == {396}
