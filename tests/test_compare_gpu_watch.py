"""The GPU is sampled during each run, not only before it: the clock a T4
shows at idle (585 MHz) says nothing about whether it slowed under load."""

from __future__ import annotations

import dataclasses
import threading
import time

from bench import compare
from tests.test_compare_quiet import _args, _run


def _state(sm, temp=60.0, power=50.0, throttle="0x0000000000000000"):
    return {"sm_mhz": sm, "temp_c": temp, "power_w": power, "throttle": throttle}


def test_throttle_mask_reads_nvidia_smi_text_and_nothing_else():
    assert compare.throttle_mask("0x0000000000000000") == 0
    assert compare.throttle_mask("0x0000000000000044") == 0x44
    assert compare.throttle_mask(" 0X4 ") == 4
    assert compare.throttle_mask("[N/A]") is None
    assert compare.throttle_mask("Not Supported") is None
    assert compare.throttle_mask("0xzz") is None


def test_throttle_reasons_are_nvmls_bits():
    # nvml.h, as vendored in NVIDIA/go-nvml at gen/nvml/nvml.h
    assert compare.THROTTLE_REASONS == {
        0x1: "gpu_idle",
        0x2: "applications_clocks",
        0x4: "sw_power_cap",
        0x8: "hw_slowdown",
        0x10: "sync_boost",
        0x20: "sw_thermal",
        0x40: "hw_thermal",
        0x80: "hw_power_brake",
        0x100: "display_clocks",
        0x200: "board_limit",
        0x400: "reliability",
    }


def test_throttle_names_decode_nvml_bits_and_keep_unknown_ones():
    assert compare.throttle_names(0) == []
    assert compare.throttle_names(0x1) == ["gpu_idle"]
    assert compare.throttle_names(0x4 | 0x40) == ["sw_power_cap", "hw_thermal"]
    assert compare.throttle_names(0x20 | 0x800) == ["sw_thermal", "0x800"]


def test_the_watch_samples_at_once_then_on_its_interval():
    readings = iter(
        [
            _state(1590, 70, 60),
            _state(1290, 74, 70, "0x0000000000000004"),
            _state(1590, 72, 65, "0x0000000000000001"),
        ]
    )
    seen = threading.Event()

    def read():
        try:
            return next(readings)
        except StopIteration:
            seen.set()
            return None

    with compare.GpuWatch(interval=0.01, read=read) as w:
        assert seen.wait(5)
    s = w.summary()
    assert s["n"] == 3
    assert (s["sm_mhz_min"], s["sm_mhz_max"]) == (1290, 1590)
    assert s["sm_mhz_mean"] == (1590 + 1290 + 1590) / 3
    assert s["temp_c_max"] == 74
    assert (s["power_w_mean"], s["power_w_max"]) == (65, 70)
    assert s["throttle_seen"] == ["gpu_idle", "sw_power_cap"]
    # idle is not a slowdown: one of three samples was slowed
    assert s["throttle_share"] == 1 / 3


def test_a_run_shorter_than_the_interval_still_has_a_sample():
    with compare.GpuWatch(interval=60, read=lambda: _state(1590)) as w:
        pass
    assert w.summary()["n"] == 1


def test_no_gpu_means_no_thread_and_no_summary(monkeypatch):
    monkeypatch.setattr(compare.shutil, "which", lambda _: None)
    with compare.GpuWatch(interval=0.01) as w:
        assert w._thread is None
    assert w.summary() is None


def test_unreadable_reasons_leave_the_share_unknown():
    with compare.GpuWatch(
        interval=60, read=lambda: _state(1590, throttle="[N/A]")
    ) as w:
        pass
    s = w.summary()
    assert s["throttle_seen"] == [] and s["throttle_share"] is None


def _during(sm_min, sm_max, temp, seen=(), share=0.0):
    return {
        "n": 10,
        "sm_mhz_min": sm_min,
        "sm_mhz_mean": (sm_min + sm_max) / 2,
        "sm_mhz_max": sm_max,
        "temp_c_max": temp,
        "power_w_mean": 50.0,
        "power_w_max": 60.0,
        "throttle_seen": list(seen),
        "throttle_share": share,
    }


def _cell(*during):
    runs = [dataclasses.replace(_run(i), gpu_during=d) for i, d in enumerate(during)]
    return compare.Cell("nanoserve/paged", 8, 8, runs, ["serve.py"])


def test_gpu_lines_give_the_clock_range_and_any_slowdown():
    assert compare.gpu_lines([_cell(None, None)]) == []
    quiet = compare.gpu_lines([_cell(_during(1500, 1590, 70, ["gpu_idle"]))])
    assert quiet == [
        "GPU during the runs (1 sampled): SM clock 1500 to 1590 MHz, at most 70 C; "
        "no throttle reason other than idle."
    ]
    slowed = compare.gpu_lines(
        [
            _cell(
                _during(1200, 1590, 76, ["sw_power_cap"], 0.5),
                _during(1590, 1590, 71),
                None,
            )
        ]
    )
    assert slowed == [
        "GPU during the runs (2 sampled): SM clock 1200 to 1590 MHz, at most 76 C; "
        "a throttle reason other than idle in 1 run(s): sw_power_cap."
    ]


def test_the_footer_carries_the_gpu_line():
    footer = compare.render_footer([_cell(_during(1500, 1590, 70))], None, 1, _args())
    assert "GPU during the runs (1 sampled)" in footer


def test_a_sandbox_that_hides_load_and_memory_is_not_called_quiet():
    runs = [
        dataclasses.replace(_run(i, load=0.0), mem_available_mb=0.0) for i in range(2)
    ]
    cells = [compare.Cell("nanoserve/paged", 1, 8, runs, ["serve.py"])]
    footer = compare.render_footer(cells, None, 2, _args())
    assert "Machine state unknown" in footer and "Machine was quiet" not in footer
    # one real reading is enough to judge the machine as before
    runs[1] = dataclasses.replace(runs[1], mem_available_mb=4096.0)
    footer = compare.render_footer(cells, None, 2, _args())
    assert "Machine was quiet" in footer


def test_runs_record_the_watch_alongside_the_reading_before():
    # the field is serialized with the run, next to gpu (before the run)
    r = dataclasses.replace(
        _run(0), gpu=_state(585), gpu_during=_during(1500, 1590, 70)
    )
    d = dataclasses.asdict(r)
    assert d["gpu"]["sm_mhz"] == 585
    assert d["gpu_during"]["sm_mhz_max"] == 1590
    assert [f.name for f in dataclasses.fields(r)][-2:] == ["gpu", "gpu_during"]


def test_samples_carry_their_read_time_and_a_window_summarises_only_its_own():
    clocks = iter([1000, 1100, 1200, 1300])
    seen = threading.Event()

    def read():
        try:
            return _state(next(clocks))
        except StopIteration:
            seen.set()
            return None

    t_before = time.perf_counter()
    with compare.GpuWatch(interval=0.01, read=read) as w:
        assert seen.wait(5)
    ts = [x["t"] for x in w.samples]
    assert ts == sorted(ts) and t_before <= ts[0] and ts[-1] <= time.perf_counter()
    assert w.summary()["n"] == 4
    mid = w.summary_between(ts[1], ts[2])
    assert mid["n"] == 2 and (mid["sm_mhz_min"], mid["sm_mhz_max"]) == (1100, 1200)
    assert w.summary_between(ts[-1] + 1, ts[-1] + 2) is None
    # the reader's dict is not changed by the stamp
    one = _state(900)
    with compare.GpuWatch(interval=60, read=lambda: one) as w2:
        pass
    assert "t" not in one and "t" in w2.samples[0]
