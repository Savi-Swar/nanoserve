"""The two-GPU decode-step profiler (bench/tp_stepprof.py), the all-reduce
bench (bench/nccl_ar.py) and the profiling session's Kaggle script
(scripts/kaggle_tp7b_profile.py), on CPU with the tiny model and gloo."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import shlex

import pytest

from bench import compare, nccl_ar
from bench import tp_stepprof as tsp

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


kp = _script("kaggle_tp7b_profile")


@pytest.mark.parametrize(
    "name,want",
    [
        (
            "ncclDevKernel_AllReduce_Sum_f16_RING_LL(ncclDevKernelArgsStorage<4096ul>)",
            "allreduce",
        ),
        (
            "void at::native::reduce_kernel<512, 1, ReduceOp<c10::Half, ArgMaxOps<c10::Half>>>",
            "sampling",
        ),
        (
            "ncclDevKernel_AllGather_RING_LL(ncclDevKernelArgsStorage<4096ul>)",
            "allgather",
        ),
        ("_fused_rope_kv_attn_gqa_kernel", "attention"),
        ("_paged_decode_attn_split_kernel", "attention"),
        ("_merge_partials_kernel", "attention"),
        ("turing_fp16_s1688gemm_fp16_128x128_ldg8_f2f_tn", "gemm"),
        ("sm75_xmma_gemm_f16f16_f16f32_f32_tn_n_tilesize128x128x32", "gemm"),
        ("cutlass_75_tensorop_f16_s1688gemm_f16_64x64_32x2_tn_align8", "gemm"),
        ("_skinny_kernel", "gemm"),
        ("_int8_gemv_kernel", "gemm"),
        ("triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0", "triton"),
        ("triton_poi_fused_mul_silu_1", "triton"),
        ("Memcpy HtoD (Pinned -> Device)", "memcpy"),
        (
            "void at::native::vectorized_elementwise_kernel<4, CUDAFunctor_add<c10::Half>>",
            "other",
        ),
    ],
)
def test_kernel_kinds(name, want):
    assert tsp.kind(name) == want


def test_union_counts_overlaps_once():
    assert tsp.union_us([]) == 0
    assert tsp.union_us([(0, 10), (5, 15), (20, 25)]) == 20
    assert tsp.union_us([(20, 25), (0, 10), (2, 3)]) == 15


def test_kernels_go_to_the_step_that_holds_their_start():
    steps = [(0.0, 100.0), (100.0, 250.0)]
    kernels = [
        ("ncclDevKernel_AllReduce", 10.0, 30.0),
        ("turing_fp16_s1688gemm_tn", 20.0, 60.0),
        ("triton_poi_fused_0", 99.0, 120.0),  # starts in step 0, ends in 1
        ("turing_fp16_s1688gemm_tn", 150.0, 200.0),
        ("late", 260.0, 270.0),  # after every step: no step's
    ]
    a, b = tsp.per_step(steps, kernels)
    assert a["kernels"] == 3 and a["busy_us"] == 50 + 21 and a["wall_us"] == 100
    assert a["idle_us"] == 100 - 71
    assert a["by_kind_us"] == {"allreduce": 20, "gemm": 40, "triton": 21}
    assert b["kernels"] == 1 and b["by_kind_us"] == {"gemm": 50}
    top = tsp.top_kernels(kernels, n=2)
    assert top[0]["name"] == "turing_fp16_s1688gemm_tn" and top[0]["us"] == 90
    assert top[0]["count"] == 2 and top[0]["kind"] == "gemm"


def test_the_profiler_runs_two_ranks_on_cpu(tmp_path):
    out = tmp_path / "r.json"
    argv = [
        "--tiny", "--device", "cpu", "--batch", "4", "--max-tokens", "12",
        "--window-start", "3", "--window-steps", "4", "--timeout", "240",
        "--out", str(out),
    ]  # fmt: skip
    assert tsp.main(argv) == 0
    d = json.loads(out.read_text())
    r0, r1 = d["ranks"]["0"], d["ranks"]["1"]
    assert d["exitcodes"] == [0, 0] and r1["mismatches"] == 0
    assert r0["passes_equal"] is True
    # the tiny model's 258-row head, split by vocabulary by default
    assert r0["lm_head"] == r1["lm_head"] == ["VocabParallelHead", [129, 64]]
    for r in (r0, r1):
        # three passes of 11 decode steps (the first token comes from the
        # prefill), the window's 4 inside the third pass's decode
        assert sorted({s["pass"] for s in r["steps"]}) == [0, 1, 2]
        assert sum(s["pass"] == 1 for s in r["steps"]) == 11
        assert r["window"]["steps"] == 4 and r["window"]["inside_decode"]
        t0, t1 = r["window"]["host_t0_t1"]
        d0, d1 = r["decode_t0_t1"]["2"]
        assert d0 < t0 < t1 < d1
    s0 = d["summary"]["0"]
    assert s0["clean_steps"] == 10 and s0["window_steps"] == 4
    # one control "step" op per clean step, timed on rank 0
    assert s0["control_step_op_ms"]["n"] == 10
    sends = [c for c in r0["control"] if c["kind"] == "send"]
    assert {c["op"] for c in sends} >= {"init", "add", "step", "evict", "stop"}
    assert all(c["kind"] == "recv" for c in r1["control"])


def test_a_window_outside_decode_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        tsp.main(["--tiny", "--device", "cpu", "--max-tokens", "12",
                  "--window-start", "8", "--window-steps", "4",
                  "--out", str(tmp_path / "r.json")])  # fmt: skip


def test_the_allreduce_bench_on_cpu(tmp_path):
    out = tmp_path / "a.json"
    argv = ["--device", "cpu", "--hidden", "64", "--rows", "1", "4",
            "--iters", "5", "--repeats", "2", "--warmup", "2", "--out", str(out)]  # fmt: skip
    assert nccl_ar.main(argv) == 0
    d = json.loads(out.read_text())
    assert d["errors"] == {} and set(d["summary"]) == {"0", "1"}
    row = d["ranks"]["0"]["4"]
    assert row["bytes"] == 4 * 64 * 4 and len(row["eager_us"]) == 2 and row["sum_ok"]
    assert "graph_us" not in row


def test_the_kaggle_script():
    assert kp.SESSION_S == 2880 and sum(kp.CAPS_S.values()) <= kp.SESSION_S
    assert set(kp.CAPS_S) == {"tests", "stepprof", "loopprof", *kp.NCCL}
    assert kp.NCCL["nccl_default"] == {} and kp.NCCL["nccl_ll"] == {"NCCL_PROTO": "LL"}
    assert kp.REVISION == _script("kaggle_tp7b_vllm").REVISION
    assert kp.ENV == {"NANOSERVE_GRAPH_PREFILL": "1", "NANOSERVE_FUSED_ATTN": "3"}
    assert "-rfEs" in kp.TESTS
    for f in [x for x in shlex.split(kp.TESTS) if x.startswith("tests/")]:
        assert (ROOT / f).exists(), f
    a = compare.parse_args(
        shlex.split(kp.LOOP_ARGS) + ["--engine", kp.ENGINE, "--model", "m"]
    )
    assert a.servers == ["nanoserve_default_tp"] and a.concurrency == [32]
    assert a.warmup_at_concurrency and a.tp == 2 and a.runs == 2
    d = tsp.parse_args(["--out", "x"])
    assert (d.batch, d.max_tokens, d.num_blocks) == (32, 128, 576)
    assert (d.window_start, d.window_steps) == (40, 20)
    assert compare.nanoserve_blocks(a, 32) == d.num_blocks


def test_the_step_mark_on_the_gpu_timeline_is_not_a_kernel():
    from types import SimpleNamespace as NS

    def ev(name, dev, a, b):
        return NS(name=name, device_type=dev, time_range=NS(start=a, end=b))

    GPU, CPU = "cuda", "cpu"
    events = [
        ev(tsp.STEP_MARK, CPU, 0, 100),  # the host range: a step
        ev(tsp.STEP_MARK, GPU, 5, 95),  # its GPU annotation: neither
        ev("turing_fp16_s1688gemm_tn", GPU, 10, 50),
        ev("ncclDevKernel_AllReduce", GPU, 50, 60),
        ev("empty", GPU, 70, 70),  # no duration: dropped
        ev("aten::linear", CPU, 10, 20),  # other host ops: dropped
    ]
    kernels, ranges = tsp.split_events(events, GPU)
    assert ranges == [(0.0, 100.0)]
    assert [k[0] for k in kernels] == [
        "turing_fp16_s1688gemm_tn",
        "ncclDevKernel_AllReduce",
    ]
    (s,) = tsp.per_step(ranges, kernels)
    assert s["busy_us"] == 50 and s["idle_us"] == 50 and "other" not in s["by_kind_us"]
