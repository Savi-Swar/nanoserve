"""bench.stepprof: the instrumentation and the report, with no model."""

from __future__ import annotations

import time

from bench import stepprof


class _Store:
    def gather_batch(self, *a):
        time.sleep(0.002)
        return "kv"

    def write_tokens(self, *a):
        return None


class _Runner:
    device = "cpu"
    dtype = "float32"
    eos_id = 0

    def __init__(self):
        self.synced = 0

    def sync(self):
        self.synced += 1

    def model(self, **kw):
        time.sleep(0.003)
        return {"logits": kw}


class _State:
    def __init__(self, runner):
        self.m = runner
        self.store = _Store()

    def step(self):
        kv = self.store.gather_batch(["t"], [1], 1)
        out = self.m.model(input_ids=kv)
        self.store.write_tokens(None, None, None)
        return out


def test_timed_accumulates_wall_time_and_syncs_around_the_call():
    runner = _Runner()
    bucket = {}
    t = stepprof.Timed(lambda x: x * 2, runner.sync, bucket, "k")
    assert t(21) == 42
    assert runner.synced == 2 and t.calls == 1
    assert bucket["k"] >= 0.0


def test_instrument_times_forward_gather_and_scatter_and_forwards_attributes():
    runner = _Runner()
    state = _State(runner)
    bucket = {}
    stepprof.instrument(state, runner, bucket)
    out = state.step()
    assert out["logits"] == {"input_ids": "kv"}
    assert set(bucket) == {"gather", "forward", "scatter"}
    assert bucket["forward"] >= 0.003 and bucket["gather"] >= 0.002
    # everything that is not .model reaches the real runner
    assert state.m.device == "cpu" and state.m.eos_id == 0
    runner.sync()
    assert state.m.synced == runner.synced


def test_render_table_and_top_ops():
    rows = [
        {
            "engine": "paged",
            "B": 8,
            "step_ms_mean": 50.0,
            "step_ms_min": 48.0,
            "step_ms_max": 53.0,
            "tok_s": 160.0,
            "phases_ms": {"gather": 5.0, "forward": 38.0, "scatter": 2.0},
            "other_ms": 6.0,
            "cpu_ms_per_step": 44.0,
            "aten_calls_per_step": 900.0,
            "top_ops": [
                {
                    "op": "aten::linear",
                    "cpu_ms_per_step": 10.0,
                    "self_cpu_ms_per_step": 1.0,
                    "calls_per_step": 197.0,
                }
            ],
        }
    ]
    table = stepprof.render_table(rows)
    assert (
        "| paged | 8 | 50.0 (48.0–53.0) | 160.0 | 5.0 | 38.0 | 2.0 | 6.0 | 44.0 | 900 |"
        in table
    )
    top = stepprof.render_top(rows[0])
    assert "aten::linear" in top and "x197" in top


def test_dev_time_reads_either_attribute_name():
    class New:
        self_device_time_total = 250.0

    class Old:
        self_device_time_total = 0
        self_cuda_time_total = 120.0

    class Cpu:
        pass

    assert stepprof._dev_time(New()) == 250.0
    assert stepprof._dev_time(Old()) == 120.0
    assert stepprof._dev_time(Cpu()) == 0.0


def test_only_device_events_count_as_gpu_busy():
    """aten::mm carries its kernels' device time too; counting it as well
    would double every eager GEMM."""
    from torch.autograd import DeviceType

    class Kernel:
        device_type = DeviceType.CUDA
        self_device_time_total = 100.0

    class Op:
        device_type = DeviceType.CPU
        self_device_time_total = 100.0

    assert stepprof._is_kernel(Kernel())
    assert not stepprof._is_kernel(Op())
    assert not stepprof._is_kernel(object())
