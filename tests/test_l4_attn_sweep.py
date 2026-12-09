"""The L4 attention sweep (scripts/l4_attn_sweep.py, docs/l4_attn_sweep.md):
the variant names, how the micro bench and the correctness mode run them,
and the repro parts that launch them."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import subprocess
import sys
import types

import pytest

from bench import fused_attn_bench as fab

ROOT = pathlib.Path(__file__).resolve().parents[1]


# two tt.dot lines as Triton prints them in ttgir: q@k^T and p@v, operands
# in fp16 on the tensor-core path
_DOT = (
    "    %{n} = tt.dot %a{n}, %b{n}, %c{n}, inputPrecision = tf32 : "
    "tensor<16x{k}x{a}, #ttg.dot_op<{{opIdx = 0, parent = #mma, kWidth = 2}}>> * "
    "tensor<{k}x64x{b}, #ttg.dot_op<{{opIdx = 1, parent = #mma, kWidth = 2}}>> -> "
    "tensor<16x64xf32, #mma> loc(#loc{n})"
)


def ttgir(*pairs):
    lines = ["module {", "    %0 = tt.load %ptr : tensor<64x128x!tt.ptr<f16>>"]
    lines += [_DOT.format(n=i + 1, k=128, a=a, b=b) for i, (a, b) in enumerate(pairs)]
    return "\n".join(lines + ["}"])


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_variant_names_map_to_kernel_arguments():
    assert fab.parse_variant("ph_L128_w8") == {
        "grouped": False, "tc": False, "block_l": 128, "num_warps": 8,
    }  # fmt: skip
    assert fab.parse_variant("gq_L64_w4") == {
        "grouped": True, "tc": False, "block_l": 64, "num_warps": 4,
    }  # fmt: skip
    assert fab.parse_variant("tc_L32_w4") == {
        "grouped": True, "tc": True, "block_l": 32, "num_warps": 4,
    }  # fmt: skip
    for bad in ("tc_L48_w4", "tc_L8_w4", "xx_L64_w4", "tc_L64", "tc_L64_w4_s2"):
        with pytest.raises(AssertionError):
            fab.parse_variant(bad)
    assert fab._tol({"tc": True}) == 8e-3 and fab._tol({"tc": False}) == 4e-3


def test_micro_times_the_sweep_variants_next_to_the_served_kernels():
    kinds = fab.micro_kinds([4], ["tc_L64_w4", "ph_L128_w8", "tc_L64_w4"])
    assert kinds == (
        "unfused", "fused", "tc_L64_w4", "ph_L128_w8", "fused_gqa", "attn_only",
    )  # fmt: skip
    assert fab.micro_kinds([4]) == ("unfused", "fused", "fused_gqa", "attn_only")
    with pytest.raises(AssertionError):
        fab.micro_kinds([4], ["tc_L60_w4"])


def test_each_variant_launches_its_configuration(monkeypatch):
    seen = []

    def fake(c, S, grouped=False, num_warps=4, block_l=None, tc=False):
        seen.append((S, grouped, tc, block_l, num_warps))

    monkeypatch.setattr(fab, "fused", fake)
    fab._variant("tc_L128_w8", 2)([{}, {}])
    fab._variant("ph_L64_w4", 4)([{}])
    fab._variant("gq_L32_w4", 1)([{}])
    fab._variant("fused", 1)([{}])
    assert seen == [
        (2, True, True, 128, 8), (2, True, True, 128, 8),
        (4, False, False, 64, 4), (1, True, False, 32, 4), (1, False, False, None, 4),
    ]  # fmt: skip


def test_the_bench_passes_tile_and_tc_to_the_kernel(monkeypatch):
    from server.kernels import fused_rope_attention as fra

    seen = {}
    monkeypatch.setattr(
        fra, "fused_rope_kv_paged_attention", lambda *a, **k: seen.update(k)
    )
    c = dict.fromkeys(
        ("q", "k", "v", "cos", "sin", "k_pool", "v_pool", "tables", "lens", "slots")
    )
    fab.fused(c, 2, **fab.parse_variant("tc_L32_w8"))
    assert seen == {
        "num_splits": 2, "grouped": True, "num_warps": 8, "block_l": 32, "tc": True,
    }  # fmt: skip


def test_the_launcher_keeps_its_default_tiles():
    # block_l None picks the old tiles: 256 per-head, GQA_BLOCK_L grouped
    import inspect

    from server.kernels import fused_rope_attention as fra

    sig = inspect.signature(fra.fused_rope_kv_paged_attention)
    assert sig.parameters["block_l"].default is None
    assert sig.parameters["tc"].default is False
    assert sig.parameters["num_stages"].default is None
    src = inspect.getsource(fra.fused_rope_kv_paged_attention)
    assert "block_l = GQA_BLOCK_L if grouped else 256" in src
    assert fra.GQA_BLOCK_L == 64
    # the served call is unchanged: no tile, no tc
    block = inspect.getsource(fra._paged_block)
    assert "tc=" not in block and "block_l" not in block


def test_dot_operand_types_are_read_from_the_ttgir():
    assert fab.dot_operand_dtypes(ttgir(("f16", "f16"), ("f16", "f16"))) == [
        ("f16", "f16"), ("f16", "f16"),
    ]  # fmt: skip
    assert fab.dot_operand_dtypes(ttgir(("f16", "f16"), ("f32", "f32"))) == [
        ("f16", "f16"), ("f32", "f32"),
    ]  # fmt: skip
    assert fab.dot_operand_dtypes(ttgir(("bf16", "bf16"))) == [("bf16", "bf16")]
    assert fab.dot_operand_dtypes(ttgir()) == []
    assert fab.dot_operand_dtypes(ttgir(("f16", "f32"))) == [("f16", "f32")]


def test_correct_checks_every_variant_and_graph_replays_the_tc_ones(monkeypatch):
    import torch

    from server.kernels import fused_rope_attention as fra

    calls, graphs = [], []
    monkeypatch.setattr(fab, "CASES", [(2, 14, 2, 64, [3, 20])])
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    real_case = fab.make_case

    def case(B, h, hkv, d, lens, device="cpu", dtype=torch.float32, seed=0, **k):
        return real_case(B, h, hkv, d, lens, "cpu", torch.float32, seed)

    monkeypatch.setattr(fab, "make_case", case)
    ref_out = torch.zeros(2, 14, 64)
    monkeypatch.setattr(fab, "reference", lambda c: (ref_out, c))
    monkeypatch.setattr(fab, "unfused_triton", lambda c, S: ref_out.clone())

    def fake(c, S, grouped=False, num_warps=4, block_l=None, tc=False):
        calls.append((S, grouped, tc, block_l, num_warps))
        pairs = [("f16", "f16")] * 2 if tc else []
        monkeypatch.setattr(
            fra, "LAST_KERNEL", types.SimpleNamespace(asm={"ttgir": ttgir(*pairs)})
        )
        return ref_out + (0.005 if tc else 0.0)

    monkeypatch.setattr(fab, "fused", fake)

    def g(grouped=False, **cfg):
        graphs.append((grouped, cfg))
        return {"pass": True}

    monkeypatch.setattr(fab, "graph_replay_check", g)
    a = types.SimpleNamespace(variants=["ph_L128_w8", "tc_L64_w4"])
    res = fab.correct(a)
    sweep = [r for r in res["cases"] if r["kernel"] in a.variants]
    assert [(r["kernel"], r["splits"]) for r in sweep] == [
        ("ph_L128_w8", 1), ("ph_L128_w8", 4), ("tc_L64_w4", 1), ("tc_L64_w4", 4),
    ]  # fmt: skip
    # 0.005 off the reference: inside the tensor-core tolerance only
    assert all(r["pass"] for r in sweep)
    assert [r["tolerance"] for r in sweep] == [4e-3, 4e-3, 8e-3, 8e-3]
    assert (4, False, False, 128, 8) in calls and (1, True, True, 64, 4) in calls
    assert graphs == [
        (False, {}), (True, {}),
        (True, {"tc": True, "block_l": 64, "num_warps": 4}),
    ]  # fmt: skip
    assert res["all_pass"]

    def off(c, S, grouped=False, num_warps=4, block_l=None, tc=False):
        return ref_out + (0.01 if tc else 0.0)

    monkeypatch.setattr(fab, "fused", off)
    res = fab.correct(a)
    assert [r["pass"] for r in res["cases"] if r["kernel"] in a.variants] == [
        True, True, False, False,
    ]  # fmt: skip
    assert not fab.correct(a)["all_pass"]

    # p@v compiled on fp32 operands: the tensor-core rows fail on that alone
    def fp32_pv(c, S, grouped=False, num_warps=4, block_l=None, tc=False):
        pairs = [("f16", "f16"), ("f32", "f32")] if tc else []
        monkeypatch.setattr(
            fra, "LAST_KERNEL", types.SimpleNamespace(asm={"ttgir": ttgir(*pairs)})
        )
        return ref_out.clone()

    monkeypatch.setattr(fab, "fused", fp32_pv)
    res = fab.correct(a)
    rows = [r for r in res["cases"] if r["kernel"] in a.variants]
    assert [r["pass"] for r in rows] == [True, True, False, False]
    assert rows[2]["dot_operand_dtypes"] == [("f16", "f16"), ("f32", "f32")]

    # a KV write that differs from the unfused path's fails the row
    def bad_write(c, S, grouped=False, num_warps=4, block_l=None, tc=False):
        if block_l == 128:
            c["k_pool"][0, 0, 0] += 1
        monkeypatch.setattr(fra, "LAST_KERNEL", None)
        return ref_out.clone()

    monkeypatch.setattr(fab, "fused", bad_write)
    res = fab.correct(a)
    rows = [r for r in res["cases"] if r["kernel"] in a.variants]
    assert [r["k_pool_bitexact"] for r in rows] == [False, False, True, True]
    assert [r["pass"] for r in rows][:2] == [False, False]


def test_repro_runs_the_sweep_parts(tmp_path):
    code = f"""
import importlib.util, json, sys
s = importlib.util.spec_from_file_location('r', {str(ROOT / "scripts" / "repro_t4.py")!r})
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
shells = []
m.shutil.which = lambda name: "/usr/bin/" + name
m.sh = lambda cmd, *a, **k: shells.append([cmd, a[0] if a else None]) or 0
m.compare = lambda *a: 0
m.cleanup = lambda: None
assert m.main() == 0
print(json.dumps({{"shells": shells, "sweep": m.ATTN_SWEEP}}))
"""
    env = {
        "NANOSERVE_ATTN_SHAPE": "7b",
        "NANOSERVE_PARTS": _load("l4_attn_sweep").PARTS,
        "NANOSERVE_OUT": str(tmp_path / "out"),
        "PATH": "/usr/bin:/bin",
    }
    got = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert got.returncode == 0, got.stderr
    res = json.loads(got.stdout.strip().splitlines()[-1])
    cmds = [(c, cap) for c, cap in res["shells"] if "tee " in c]
    assert len(cmds) == 2 and all(cap == 1200 for _, cap in cmds)
    (corr, _), (sweep, _) = cmds
    v = res["sweep"]
    assert f"bench.fused_attn_bench correct --variants {v} --out" in corr
    assert "attn_correct.json" in corr
    assert (
        f"bench.fused_attn_bench micro --shape 7b --ctx 80 396 --shared 0 320 "
        f"--batches 8 32 --splits 1 2 4 --variants {v} --out" in sweep
    )
    assert "attn_sweep.json" in sweep
    for kind in v.split():
        fab.parse_variant(kind)
    doc = (ROOT / "docs" / "l4_attn_sweep.md").read_text()
    # the doc's candidate list and the run's are the same list
    assert set(re.findall(r"`((?:ph|gq|tc)_L\d+_w\d+)`", doc)) == set(v.split())
    assert len(v.split()) == len(set(v.split())) == 10


def test_wrapper_runs_setup_then_the_sweep(monkeypatch, tmp_path):
    w = _load("l4_attn_sweep")
    assert w.ENV["NANOSERVE_ATTN_SHAPE"] == "7b" and w._is_sha(w.REF)
    assert w.PARTS == "attn_correct,attn_sweep"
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
    repro = [e for c, e in calls if c[-1].endswith("scripts/repro_t4.py")]
    assert [e["NANOSERVE_PARTS"] for e in repro] == ["setup", w.PARTS]
    # no weight fetch: the sweep loads no model
    assert not any("snapshot_download" in " ".join(c) for c, _ in calls)
    doc = (ROOT / "docs" / "l4_attn_sweep.md").read_text()
    assert f"`{w.PARTS}`" in doc


def test_wrapper_ref_is_a_commit_in_this_history():
    w = _load("l4_attn_sweep")

    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)

    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")
    assert git("cat-file", "-e", f"{w.REF}^{{commit}}").returncode == 0
    assert git("merge-base", "--is-ancestor", w.REF, "HEAD").returncode == 0
