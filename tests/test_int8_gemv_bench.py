"""bench/int8_gemv_bench.py's model-free parts, and the T4 profile kernel
(scripts/kaggle_int8_gemv_profile.py), read without running it."""

from __future__ import annotations

import ast
import pathlib
import shlex

from bench import int8_gemv_bench as b

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "kaggle_int8_gemv_profile.py"

QWEN15 = [
    {"name": "q", "N": 1536, "K": 1536, "bias": True, "count": 28},
    {"name": "k", "N": 256, "K": 1536, "bias": True, "count": 28},
    {"name": "v", "N": 256, "K": 1536, "bias": True, "count": 28},
    {"name": "o", "N": 1536, "K": 1536, "bias": False, "count": 28},
    {"name": "gate", "N": 8960, "K": 1536, "bias": False, "count": 28},
    {"name": "up", "N": 8960, "K": 1536, "bias": False, "count": 28},
    {"name": "down", "N": 1536, "K": 8960, "bias": False, "count": 28},
]


def test_unique_shapes_merge_projections_of_one_shape():
    u = b.unique_shapes(QWEN15)
    assert [(s["name"], s["count"]) for s in u] == [
        ("q", 28),
        ("k+v", 56),
        ("o", 28),
        ("gate+up", 56),
        ("down", 28),
    ]
    assert sum(s["count"] for s in u) == 196  # every projection, once


def test_candidates_fit_in_registers_and_split_only_long_k():
    for M in (1, 2, 4, 8):
        for N, K in ((1536, 1536), (256, 1536), (1536, 8960)):
            cs = b.candidates(M, N, K)
            assert cs and all(b.fits(M, c) for c in cs)
            assert all(K // c["split_k"] >= c["block_k"] for c in cs)
    assert not b.fits(8, {"block_n": 128, "block_k": 256})
    assert b.fits(1, {"block_n": 128, "block_k": 256})
    assert len(b.candidates(1, 1536, 1536, quick=True)) == 6


def test_the_step_estimate_sums_projection_time_by_count():
    rows = [
        {"M": 1, "count": 28, "ms": {a: {"runs": [v, v]} for a, v in m.items()}}
        for m in (
            {"fp16": 0.02, "aten": 0.08, "kernel": 0.015},
            {"fp16": 0.04, "aten": 0.2, "kernel": 0.03},
        )
    ]
    est = b.step_estimate(rows)["1"]
    assert abs(est["fp16"] - 28 * 0.06) < 1e-12
    assert abs(est["aten"] - 28 * 0.28) < 1e-12
    assert abs(est["kernel"] - 28 * 0.045) < 1e-12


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
                    if isinstance(node.value, ast.JoinedStr):
                        out[t.id] = "".join(
                            v.value if isinstance(v, ast.Constant) else "{}"
                            for v in node.value.values
                        )
    return out


def test_the_profile_script_runs_the_kernels_tests_bench_and_served_arms():
    c = _consts()
    text = SCRIPT.read_text()
    tests = [w for w in shlex.split(c["TESTS"]) if w.startswith("tests/")]
    assert "tests/test_int8_gemv.py" in tests
    assert all((ROOT / t).exists() for t in tests)
    assert c["CAPS_S"] == {"tests": 480, "bench": 900, "served": 720}
    served = shlex.split(c["SERVED_ARGS"])
    i = served.index("--modes")
    assert served[i + 1 : i + 3] == ["int8", "int8_aten"]
    assert served[served.index("--engine") + 1] == "paged_fused_graph"
    assert served[served.index("--rounds") + 1] == "2"
    assert "--rows 1 4 8" in c["BENCH_ARGS"]
    # the served arms run with the table the bench wrote
    assert 'env={"NANOSERVE_INT8_GEMV_TABLE": f"{OUT}/{TABLE_JSON}"}' in text
    assert 'SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")' in text
    assert "unscored" in text.split('"""')[1]


GATE = ROOT / "results" / "int8_gemv_t4" / "interpret"


def test_the_docs_gate_outcome_is_the_committed_runs():
    import json

    recs = [json.loads(x) for x in (GATE / "mutants.jsonl").read_text().splitlines()]
    base = [r for r in recs if r["mutant"] == "base"]
    muts = [r for r in recs if r["mutant"] != "base"]
    assert [r["verdict"] for r in base] == ["PASS"]
    assert len(muts) == 17 and all(r["verdict"] == "KILLED" for r in muts)
    assert {r["kernel_sha"] for r in recs} == {
        "bf042919e89a4980534c74ccbf4d5caa921d54eb"
    }
    # the runner's mutant table is the one committed
    runner = (GATE / "mutants_int8_gemv.py.txt").read_text()
    for r in muts:
        assert f'"{r["mutant"]}": (' in runner, r["mutant"]
    t = (GATE / "base.log").read_text()
    cases, _ = json.JSONDecoder().raw_decode(t[t.index('{\n "') :])
    worst = max(v["worst_err_over_tol"] for v in cases.values())
    vs = [v["vs_torch_over_tol"] for v in cases.values() if "vs_torch_over_tol" in v]
    doc = " ".join((ROOT / "docs" / "int8_gemv_t4.md").read_text().split())
    for text in (
        f"all {len(cases)} cases inside the bound, the worst at {worst:.2f} of it",
        f"the {len(vs)} cases whose K is a multiple of 16 inside the kernel's bound "
        f"plus torch's against torch's `int8pack_mm`, the worst at {max(vs):.2f} of it",
        f"{len(muts)} of {len(muts)} hand mutants killed",
        "The gate passed on Linux runners (Triton 3.9.0's interpreter) at bf042919",
    ):
        assert text in doc, text
