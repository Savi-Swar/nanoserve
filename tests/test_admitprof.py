"""bench.admitprof on the tiny model: bursts with the prefill-first rule off
and on, the admission split on both paths, the batch-1 step."""

from __future__ import annotations

import time

import pytest

from bench import admitprof as ap
from tests.tiny import tiny_runner

SHORT = [f"short prompt number {i}" for i in range(8)]
# a shared prefix past PREFIX_MIN_TOKENS (128; the byte tokenizer gives one
# token per character)
SHARED = ["You are a careful assistant. " * 6 + f"Question {i}?" for i in range(8)]


@pytest.fixture(scope="module")
def svc():
    s = ap.make_service(tiny_runner(), "paged", max_batch=8, num_blocks=256)
    yield s
    s.engine.stop()


def test_until_full_stops_at_the_first_full_step():
    ev = [("add", 1), ("step", 1), ("add", 3), ("step", 4), ("step", 4)]
    assert ap.until_full(ev, 4) == ev[:4]


def test_bursts_off_and_on(svc):
    rows = ap.run_bursts(svc, {"short": SHORT}, [4], reps=2, spread_ms=5.0, tokens=4)
    assert len(rows) == 4 and [r["prefill_first"] for r in rows] == [
        False,
        True,
        True,
        False,
    ]
    for r in rows:
        assert len(r["ttft_ms"]) == 4 and all(t > 0 for t in r["ttft_ms"])
        # every request admitted once; on the tiny model early requests can
        # finish before the last arrive, so the batch need not fill
        assert sum(r["prefills"]) == 4 and r["statuses"] == ["done"]
        assert r["events"][0] == ["add", r["prefills"][0]]
    summ = ap.summarize_bursts(rows)
    assert [(s["c"], s["prefill_first"], s["bursts"]) for s in summ] == [
        (4, False, 2),
        (4, True, 2),
    ]
    assert svc.engine.prefill_first is False


def test_split_miss_and_hit(svc):
    model, st = svc.m, svc.engine.state
    svc.generate(SHARED[0], max_tokens=2, ignore_eos=True)  # cache the prefix
    miss = ap.split(model, st, SHORT, "miss", 3, reps=2)
    hit = ap.split(model, st, SHARED, "hit", 3, reps=2)
    assert st.size == 0
    assert miss["cached_tokens"] == [0, 0, 0] and "gather" not in miss["phases_ms"]
    assert all(c > 0 for c in hit["cached_tokens"]) and "gather" in hit["phases_ms"]
    for r in (miss, hit):
        assert r["admit_ms_min"] <= r["admit_ms_median"] <= r["admit_ms_max"]
        assert r["phases_ms"]["forward_eager"] > 0 and r["phases_ms"]["kv_write"] > 0
        assert r["phase_calls"]["forward_eager"] == 1
        assert r["instrumented_ms"] >= sum(r["phases_ms"].values())
    # the timers are gone afterwards
    import server.paged_exec as pe

    assert not isinstance(pe._sample_batch, ap.Timed)
    assert "forward" not in vars(st.m.model) and "gather_batch" not in vars(st.store)


def test_step_b1(svc):
    r = ap.step_b1(svc.m, svc.engine.state, SHORT[0], reps=3)
    assert r["step_ms_min"] <= r["step_ms_median"] <= r["step_ms_max"]
    assert svc.engine.state.size == 0


def test_event_log_restores_the_state(svc):
    st = svc.engine.state
    with ap.EventLog(st) as log:
        svc.generate(SHORT[1], max_tokens=3, ignore_eos=True)
    assert log.events[0] == ("add", 1) and ("step", 1) in log.events
    assert "add" not in vars(st) and "step" not in vars(st)


def test_send_offsets_span_the_spread_evenly():
    offs = ap.send_offsets(32, 15.0)
    assert len(offs) == 32 and offs[0] == 0.0
    assert offs[-1] == pytest.approx(0.015)
    gaps = [b - a for a, b in zip(offs, offs[1:])]
    assert max(gaps) - min(gaps) < 1e-12 and gaps[0] == pytest.approx(0.015 / 31)
    assert ap.send_offsets(1, 15.0) == [0.0]


def test_steps_before_full():
    f = ap.steps_before_full
    assert f([("add", 1), ("step", 1), ("add", 3), ("step", 4)], 4) == 1
    assert f([("add", 1), ("add", 3), ("step", 4)], 4) == 0
    assert f([("add", 1), ("step", 1), ("step", 1), ("add", 3), ("step", 4)], 4) == 2
    assert f([("add", 1), ("step", 1), ("add", 2), ("step", 3)], 4) is None


def test_the_defaults_are_what_the_prediction_describes():
    import pathlib

    a = ap.parse_args([])
    assert (a.spread_ms, a.burst_reps, a.burst_tokens) == (15.0, 5, 16)
    assert a.concurrency == [8, 32] and a.batches == [1, 7, 31] and a.reps == 5
    doc = " ".join(
        (pathlib.Path(__file__).resolve().parents[1] / "docs" / "l4_admit.md")
        .read_text()
        .split()
    )
    assert "evenly over the next 15 ms" in doc and "five reps" in doc
    assert "each request generates 16 tokens" in doc and "B = 1, 7 and 31" in doc
    assert "median of 5" in doc
    assert "starts with one untimed burst at the same concurrency" in doc
    assert "off first in even reps and on first in odd ones" in doc


@pytest.mark.parametrize("flag,steps", [(False, 1), (True, 0)])
def test_a_burst_whose_first_request_is_admitted_alone(svc, flag, steps):
    """Deterministic shape: the first add of the burst holds until the other
    c-1 requests are queued, so the first prefill is exactly one request.
    Off, the batch steps once before the rest are admitted; on, it does not;
    and the flag is the one the burst asked for while it runs."""
    import threading

    eng, st, c = svc.engine, svc.engine.state, 4
    seen, first = [], threading.Event()
    real_add = st.add

    def hold_first(reqs):
        seen.append(eng.prefill_first)
        if not first.is_set():
            first.set()
            t = time.perf_counter()
            while eng._q.qsize() < c - 1 and time.perf_counter() - t < 10:
                time.sleep(0.001)
        return real_add(reqs)

    st.add = hold_first
    try:
        r = ap.burst(svc, SHORT, c, spread_ms=60.0, tokens=8, prefill_first=flag)
    finally:
        vars(st).pop("add", None)
    assert r["prefills"] == [1, c - 1]
    assert r["steps_before_full"] == steps
    assert set(seen) == {flag}
    assert r["send_offsets_ms"] == pytest.approx([0.0, 20.0, 40.0, 60.0])
    assert eng.prefill_first is flag
    eng.prefill_first = False


def test_run_bursts_warms_each_cell_and_alternates_the_arms(svc, monkeypatch):
    calls = []

    def fake(svc_, prompts, c, spread, tokens, flag):
        calls.append((c, flag))
        return {"c": c, "prefill_first": flag, "ttft_p50_ms": 1.0, "prefills": [c]}

    monkeypatch.setattr(ap, "burst", fake)
    rows = ap.run_bursts(svc, {"short": SHORT}, [2, 4], reps=3, spread_ms=1.0, tokens=2)
    per_c = [(False,), (False, True), (True, False), (False, True)]
    want = [(c, f) for c in (2, 4) for arm in per_c for f in arm]
    assert calls == want
    # the untimed warm burst is not in the rows
    assert len(rows) == 12 and [r["rep"] for r in rows[:6]] == [0, 0, 1, 1, 2, 2]


def test_kernel_kind_files_attention_before_gemm():
    # the kernel names from results/l4_admit/admitprof.json
    fmha = "fmha_cutlassF_f16_aligned_64x128_rf_sm80(PyTorchMemEffAttention::AttentionKernel<cutlass::half_t"
    assert ap.kernel_kind(fmha) == "attention"
    assert (
        ap.kernel_kind(
            "void cutlass::Kernel2<cutlass_80_tensorop_f16_s16816gemm_relu_f16_256x128>"
        )
        == "gemm"
    )
    assert (
        ap.kernel_kind("ampere_fp16_s16816gemm_fp16_128x128_ldg8_f2f_stages_64x3_tn")
        == "gemm"
    )
    assert (
        ap.kernel_kind("pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits>")
        == "attention"
    )
    assert ap.kernel_kind("_fused_rope_kv_attn_gqa_kernel") == "attention"
    assert (
        ap.kernel_kind(
            "void at::native::elementwise_kernel<128, 4, direct_copy_kernel_cuda>"
        )
        == "rest"
    )
    assert ap.kernel_kind("aten::scaled_dot_product_attention") == "rest"


def test_kernel_split_files_the_attention_kernel_under_attention():
    import types

    from torch.autograd import DeviceType

    def ev(key, us, count=1):
        return types.SimpleNamespace(
            key=key, count=count, device_type=DeviceType.CUDA, self_device_time_total=us
        )

    evs = [
        ev(
            "fmha_cutlassF_f16_aligned_64x128_rf_sm80(PyTorchMemEffAttention",
            20_000.0,
            28,
        ),
        ev(
            "ampere_fp16_s16816gemm_fp16_128x128_ldg8_f2f_stages_64x3_tn", 150_000.0, 56
        ),
        ev(
            "void at::native::elementwise_kernel<direct_copy_kernel_cuda>",
            30_000.0,
            112,
        ),
    ]
    prof = types.SimpleNamespace(key_averages=lambda: evs)
    r = ap.kernel_split(prof, 1)
    assert r["attention_ms"] == pytest.approx(20.0)
    assert r["gemm_ms"] == pytest.approx(150.0)
    assert r["rest_ms"] == pytest.approx(30.0) and r["gpu_busy_ms"] == pytest.approx(
        200.0
    )
