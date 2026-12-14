"""bench.fused_default_summary on made-up sessions: what counts as a valid
run, what each item needs, and the decision rule (docs/fused_default.md)."""

from __future__ import annotations

import copy
import json

import pytest

from bench import fused_default_summary as fd

SHA = "a" * 40
# tokens/s by arm and concurrency: default 6% over launch off at 1 and 8,
# 4% at 32; launch off 0.95, 0.89 and 0.91 of vLLM
BASE = {
    "vllm": {1: 67.0, 8: 500.0, 32: 1400.0},
    "unfused": {1: 63.65, 8: 445.0, 32: 1274.0},
    "default": {1: 67.47, 8: 471.7, 32: 1325.0},
}
TTFT = {
    "vllm": {1: 42.0, 8: 78.0, 32: 160.0},
    "unfused": {1: 57.0, 8: 120.0, 32: 215.0},
    "default": {1: 57.5, 8: 119.0, 32: 214.0},
}
TPOT = {
    "vllm": {1: 14.6, 8: 15.5, 32: 21.4},
    "unfused": {1: 15.3, 8: 17.1, 32: 23.3},
    "default": {1: 14.2, 8: 16.0, 32: 22.3},
}


def _runs(arm, c, scale=1.0, sha_of=lambda arm, c, p: f"t{c}-{p}"):
    out = []
    for k in range(fd.RUNS):
        out.append(
            {
                "run": k,
                "tokens_per_s": BASE[arm][c] * scale * (1 + 0.002 * (k - 1)),
                "ttft_p50_ms": TTFT[arm][c],
                "tpot_p50_ms": TPOT[arm][c],
                "errors": 0,
                "samples": [
                    {"prompt_id": p, "text_sha": sha_of(arm, c, p)} for p in range(8)
                ],
                "gpu_during": {
                    "n": 10,
                    "sm_mhz_min": 585.0,
                    "sm_mhz_mean": 1300.0,
                    "sm_mhz_max": 1500.0,
                    "temp_c_max": 50.0,
                    "power_w_mean": 66.0,
                    "throttle_seen": ["sw_power_cap"],
                    "throttle_share": 0.9,
                },
            }
        )
    return out


def _file(order):
    cells = []
    for c in fd.CONCURRENCY:
        for arm, server in fd.ARMS.items():
            cells.append(
                {
                    "server": server,
                    "concurrency": c,
                    "server_info": None
                    if arm == "vllm"
                    else {"fused_attn": fd.FLAGS[arm]},
                    "runs": _runs(arm, c),
                }
            )
    return {
        "environment": {
            "git": SHA[:7],
            "git_dirty": False,
            "vllm": "0.34.0",
            "gpu": "Tesla T4, 15360 MiB, 620.70.06",
            "nanoserve_env": {"NANOSERVE_MODEL": "Qwen/Qwen2.5-1.5B-Instruct"},
        },
        "complete": True,
        "cells": cells,
    }


def _gate():
    return {
        "variable_unset": True,
        "engine_default": True,
        "all_pass": True,
        "cells": [{"pass": True} for _ in range(fd.GATE_CELLS)],
    }


@pytest.fixture
def good(tmp_path):
    """A session where every item holds."""

    def write(name, obj):
        (tmp_path / name).write_text(json.dumps(obj))

    for o in fd.ORDERS:
        write(f"short_fd_{o}.json", _file(o))
        write(f"short_fd_{o}.result.json", {"rc": 0})
    write("setup.result.json", {"sha": SHA, "dirty": ""})
    write("cuda.result.json", {"rc": 0, "tests": 12, "skipped": 0, "failures": 0})
    write("fused_gate.result.json", {"rc": 0})
    write("fused_gate.json", _gate())
    return tmp_path


def _edit(path, name, fn):
    d = json.loads((path / name).read_text())
    fn(d)
    (path / name).write_text(json.dumps(d))


def _cell(d, arm, c):
    (x,) = [
        x for x in d["cells"] if x["server"] == fd.ARMS[arm] and x["concurrency"] == c
    ]
    return x


def _ref():
    return {
        "cells": {
            "short": {
                o: {"vllm": {str(c): {"mean": BASE["vllm"][c]} for c in fd.CONCURRENCY}}
                for o in fd.ORDERS
            }
        }
    }


def _score(path):
    s = fd.session(str(path))
    return s, fd.predict(s, _ref()), fd.decide(s)


def test_the_good_session_hits_every_item(good):
    s, p, d = _score(good)
    assert p["complete"] and p["hits"] == 10 == len(p["items"])
    assert all(i["hit"] for i in p["items"].values())
    assert d == {
        "complete": True,
        "gate": True,
        "slower_in_each_order_at": [],
        "gain_claimed_at": [1, 8, 32],
        "default": "stays",
    }
    rows = fd.scoreboard(s)
    assert rows["c8"]["met"] and rows["c1"]["met"] and not rows["ttft"]["met"]
    x = s["cells"]["8"]["vllm_first"]
    assert x["default_over_unfused"] == pytest.approx(471.7 / 445.0)
    assert x["default_over_vllm"] == pytest.approx(471.7 / 500.0)
    assert x["tpot_delta_ms"] == pytest.approx(-1.1)


def test_the_bands_are_the_docs_arithmetic():
    """Item 3's bands are the 0.7 to 1.5 ms saving over the 12-08 request."""
    for c, (ttft, step) in {1: (57, 15.33), 8: (133, 17.15), 32: (222, 23.34)}.items():
        lo, hi = fd.PRED_DEFAULT_OVER_UNFUSED[c]
        req = ttft + 127 * step
        small = req / (req - 127 * 0.7)
        large = req / (req - 127 * 1.5)
        assert lo <= small and large <= hi + 0.005, (c, small, large)
        assert small - lo < 0.012 and hi - large < 0.012, (c, small, large)
    # item 5 sits inside the product of items 3 and 4
    for c in fd.CONCURRENCY:
        a, b = fd.PRED_DEFAULT_OVER_UNFUSED[c], fd.PRED_UNFUSED_OVER_VLLM[c]
        lo, hi = fd.PRED_DEFAULT_OVER_VLLM[c]
        assert a[0] * b[0] <= lo < hi <= a[1] * b[1], c


def test_a_missing_cell_scores_nothing(good):
    _edit(
        good,
        "short_fd_vllm_first.json",
        lambda d: d["cells"].remove(_cell(d, "default", 32)),
    )
    s, p, d = _score(good)
    assert p == {"complete": False, "items": {}, "hits": None}
    assert d == {"complete": False}
    assert fd.summarize(str(good), None)["scoreboard"] is None


def test_one_order_alone_scores_nothing(good):
    (good / "short_fd_nanoserve_first.json").unlink()
    assert not _score(good)[1]["complete"]


@pytest.mark.parametrize(
    "name, fn",
    [
        ("setup.result.json", lambda d: d.update(sha="b" * 40)),
        ("setup.result.json", lambda d: d.update(dirty=" M serve.py")),
        ("short_fd_vllm_first.result.json", lambda d: d.update(rc=124)),
        ("short_fd_nanoserve_first.json", lambda d: d.update(complete=False)),
        (
            "short_fd_vllm_first.json",
            lambda d: d["environment"].update(git_dirty=True),
        ),
        ("short_fd_vllm_first.json", lambda d: d["environment"].update(git="bbbbbbb")),
        ("short_fd_vllm_first.json", lambda d: d["environment"].update(vllm="0.35.0")),
        (
            "short_fd_vllm_first.json",
            lambda d: d["environment"].update(gpu="NVIDIA L4, 23034 MiB"),
        ),
        (
            "short_fd_nanoserve_first.json",
            lambda d: d["environment"]["nanoserve_env"].update(
                NANOSERVE_FUSED_ATTN="1"
            ),
        ),
        (
            "short_fd_vllm_first.json",
            lambda d: _cell(d, "default", 8)["server_info"].update(fused_attn="0"),
        ),
        (
            "short_fd_vllm_first.json",
            lambda d: _cell(d, "unfused", 1)["server_info"].update(fused_attn="1"),
        ),
        (
            "short_fd_vllm_first.json",
            lambda d: _cell(d, "default", 32).update(server_info=None),
        ),
        (
            "short_fd_nanoserve_first.json",
            lambda d: _cell(d, "vllm", 8)["runs"][1].update(errors=1),
        ),
        (
            "short_fd_nanoserve_first.json",
            lambda d: _cell(d, "unfused", 8)["runs"].pop(),
        ),
    ],
)
def test_item_1_fails_on_each_way_the_run_can_be_off(good, name, fn):
    _edit(good, name, fn)
    s, p, _ = _score(good)
    assert p["complete"] and not p["items"]["1"]["hit"]
    assert not fd.valid(s)


@pytest.mark.parametrize(
    "name, fn",
    [
        ("cuda.result.json", lambda d: d.update(rc=1)),
        ("cuda.result.json", lambda d: d.update(skipped=1)),
        ("cuda.result.json", lambda d: d.update(tests=0)),
        ("fused_gate.result.json", lambda d: d.update(rc=124)),
        ("fused_gate.json", lambda d: d.update(all_pass=False)),
        ("fused_gate.json", lambda d: d.update(variable_unset=False)),
        ("fused_gate.json", lambda d: d["cells"].pop()),
        ("fused_gate.json", lambda d: d["cells"][4].update({"pass": False})),
    ],
)
def test_a_failed_gate_reverts_the_default(good, name, fn):
    _edit(good, name, fn)
    s, p, d = _score(good)
    assert not p["items"]["2"]["hit"] and not fd.gate_ok(s)
    assert d["default"] == "reverted" and d["gate"] is False
    # the timings alone would have kept it
    assert d["slower_in_each_order_at"] == [] and d["gain_claimed_at"] == [1, 8, 32]


def test_a_missing_gate_file_reverts_the_default(good):
    (good / "fused_gate.json").unlink()
    assert _score(good)[2]["default"] == "reverted"


def _scale(arm, c, k):
    def fn(d):
        for r in _cell(d, arm, c)["runs"]:
            r["tokens_per_s"] *= k

    return fn


def test_slower_in_each_order_reverts(good):
    for o in fd.ORDERS:
        _edit(good, f"short_fd_{o}.json", _scale("default", 32, 0.93))
    s, p, d = _score(good)
    assert d["slower_in_each_order_at"] == [32] and d["default"] == "reverted"
    assert d["gain_claimed_at"] == [1, 8]


def test_slower_in_one_order_does_not_revert_and_claims_nothing_there(good):
    _edit(good, "short_fd_vllm_first.json", _scale("default", 32, 0.93))
    s, p, d = _score(good)
    assert d["default"] == "stays" and d["slower_in_each_order_at"] == []
    assert d["gain_claimed_at"] == [1, 8]
    assert not p["items"]["3"]["hit"]


def test_a_gain_inside_the_noise_is_not_claimed(good):
    # default 0.1% over launch off at 8 in both orders: ranges overlap
    for o in fd.ORDERS:
        _edit(good, f"short_fd_{o}.json", _scale("default", 8, 445.4 / 471.7))
    s, p, d = _score(good)
    assert d["default"] == "stays" and d["gain_claimed_at"] == [1, 32]
    assert not p["items"]["3"]["hit"]


def test_a_gain_apart_in_one_order_only_is_not_claimed(good):
    # at 32 the launch-off server's runs spread into the default's in one order
    def fn(d):
        runs = _cell(d, "unfused", 32)["runs"]
        runs[0]["tokens_per_s"] = 1326.0
        runs[1]["tokens_per_s"] = 1222.0

    _edit(good, "short_fd_vllm_first.json", fn)
    s, p, d = _score(good)
    xs = [s["cells"]["32"][o] for o in fd.ORDERS]
    assert [x["default_unfused_apart"] for x in xs] == [False, True]
    assert all(x["default_over_unfused"] > 1 for x in xs)
    assert d["gain_claimed_at"] == [1, 8] and d["default"] == "stays"


def test_a_loss_apart_in_one_order_only_does_not_revert(good):
    # slower in both orders at 32, but the ranges overlap in one of them
    for o in fd.ORDERS:
        _edit(good, f"short_fd_{o}.json", _scale("default", 32, 0.93))

    def fn(d):
        runs = _cell(d, "unfused", 32)["runs"]
        runs[0]["tokens_per_s"] = 1230.0
        runs[1]["tokens_per_s"] = 1318.0

    _edit(good, "short_fd_nanoserve_first.json", fn)
    s, p, d = _score(good)
    xs = [s["cells"]["32"][o] for o in fd.ORDERS]
    assert [x["default_unfused_apart"] for x in xs] == [True, False]
    assert all(x["default_over_unfused"] < 1 for x in xs)
    assert d["slower_in_each_order_at"] == [] and d["default"] == "stays"


def test_the_ttft_row_needs_each_order(good):
    for arm in ("default", "unfused"):
        _edit(good, "short_fd_vllm_first.json", _set(arm, 1, "ttft_p50_ms", 45.0))
    rows = fd.scoreboard(_score(good)[0])
    assert rows["ttft"]["measured"][0] < 1.10 < rows["ttft"]["measured"][1]
    assert rows["ttft"]["met"] is False


def test_item_3_needs_the_ranges_apart_at_8_in_each_order(good):
    # inside the band, but one run of the launch-off server reaches the default
    def fn(d):
        _cell(d, "unfused", 8)["runs"][0]["tokens_per_s"] = 472.0
        _cell(d, "unfused", 8)["runs"][1]["tokens_per_s"] = 431.5

    _edit(good, "short_fd_nanoserve_first.json", fn)
    s, p, _ = _score(good)
    x = s["cells"]["8"]["nanoserve_first"]
    assert fd._in(x["default_over_unfused"], fd.PRED_DEFAULT_OVER_UNFUSED[8])
    assert p["items"]["3"]["apart_at_8"] == [True, False]
    assert not p["items"]["3"]["hit"]


@pytest.mark.parametrize(
    "item, arm, c, k",
    [
        ("3", "default", 1, 1.06),
        ("4", "vllm", 8, 1.06),
        ("5", "vllm", 32, 0.94),
        ("10", "vllm", 1, 1.05),
    ],
)
def test_a_ratio_out_of_band_in_one_order_misses_its_item(good, item, arm, c, k):
    assert _score(good)[1]["items"][item]["hit"]
    _edit(good, "short_fd_nanoserve_first.json", _scale(arm, c, k))
    assert not _score(good)[1]["items"][item]["hit"]


def _set(arm, c, key, value):
    def fn(d):
        for r in _cell(d, arm, c)["runs"]:
            r[key] = value

    return fn


@pytest.mark.parametrize(
    "item, arm, c, key, value",
    [
        ("6", "default", 8, "tpot_p50_ms", 16.6),
        ("6", "default", 32, "tpot_p50_ms", 21.5),
        ("7", "default", 1, "ttft_p50_ms", 61.0),
        ("7", "vllm", 1, "ttft_p50_ms", 50.0),
    ],
)
def test_a_latency_out_of_band_in_one_order_misses_its_item(
    good, item, arm, c, key, value
):
    _edit(good, "short_fd_vllm_first.json", _set(arm, c, key, value))
    assert not _score(good)[1]["items"][item]["hit"]


def test_item_8_needs_every_prompt_the_same_at_1(good):
    def fn(d):
        _cell(d, "default", 1)["runs"][2]["samples"][5]["text_sha"] = "other"

    _edit(good, "short_fd_nanoserve_first.json", fn)
    p = _score(good)[1]
    assert p["items"]["8"]["measured"][1] == {"prompts": 8, "same": 7, "overlap": 8}
    assert not p["items"]["8"]["hit"]


def test_item_8_ignores_text_at_8(good):
    def fn(d):
        _cell(d, "default", 8)["runs"][2]["samples"][5]["text_sha"] = "other"

    _edit(good, "short_fd_nanoserve_first.json", fn)
    assert _score(good)[1]["items"]["8"]["hit"]


def test_item_9_and_the_rows_go_by_the_worse_order(good):
    # default at 0.895 of vLLM at 8 in one order: the row is not met
    _edit(good, "short_fd_vllm_first.json", _scale("default", 8, 447.5 / 471.7))
    s, p, _ = _score(good)
    rows = fd.scoreboard(s)
    assert rows["c8"]["measured"][0] < 0.90 < rows["c8"]["measured"][1]
    assert rows["c8"]["met"] is False and not p["items"]["9"]["hit"]


def test_the_ttft_row_met_would_miss_item_9(good):
    for o in fd.ORDERS:
        _edit(good, f"short_fd_{o}.json", _set("default", 1, "ttft_p50_ms", 45.0))
        _edit(good, f"short_fd_{o}.json", _set("unfused", 1, "ttft_p50_ms", 45.0))
    s, p, _ = _score(good)
    assert fd.scoreboard(s)["ttft"]["met"] is True
    assert not p["items"]["9"]["hit"]


def test_the_c1_row_needs_each_order(good):
    _edit(good, "short_fd_vllm_first.json", _scale("default", 1, 66.9 / 67.47))
    rows = fd.scoreboard(_score(good)[0])
    assert rows["c1"]["measured"][0] < 1.0 < rows["c1"]["measured"][1]
    assert rows["c1"]["met"] is False


def test_item_10_is_left_out_without_the_reference(good):
    s = fd.session(str(good))
    assert "10" not in fd.predict(s)["items"]


def test_the_cli_writes_both_files(good, tmp_path, capsys):
    out, md = good / "summary.json", good / "summary.md"
    assert fd.main([str(good), "--out", str(out), "--md", str(md)]) == 0
    got = json.loads(out.read_text())
    assert got["decide"]["default"] == "stays"
    assert got["predict"]["hits"] == 10
    text = md.read_text()
    assert "| 8 | vllm first |" in text and "| 10 | hit |" in text
    assert text in capsys.readouterr().out


def test_the_cli_fails_on_an_incomplete_session(good):
    (good / "short_fd_vllm_first.json").unlink()
    assert fd.main([str(good)]) == 1


def test_the_helpers_do_not_share_state():
    a = _file("vllm_first")
    b = copy.deepcopy(a)
    _cell(a, "default", 8)["runs"][0]["tokens_per_s"] = 1.0
    assert _cell(b, "default", 8)["runs"][0]["tokens_per_s"] != 1.0
