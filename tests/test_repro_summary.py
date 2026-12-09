"""bench.repro_summary reads a scripts/repro_t4.py output directory: the
headline ratios against vLLM and each ablation against the full
configuration, pooled over the two blocks."""

from __future__ import annotations

import json
import os

import pytest

from bench import repro_summary as rs

NS = rs.NANOSERVE_PREFIX


def _run(tps, sm=(1500, 1590), seen=("gpu_idle",), share=0.0):
    return {
        "tokens_per_s": tps,
        # latency medians that move against tokens/s, so cells differ
        "ttft_p50_ms": 50_000 / tps,
        "tpot_p50_ms": 8_000 / tps,
        "gpu_during": {
            "n": 5,
            "sm_mhz_min": sm[0],
            "sm_mhz_mean": sum(sm) / 2,
            "sm_mhz_max": sm[1],
            "temp_c_max": 70.0,
            "power_w_mean": 60.0,
            "power_w_max": 70.0,
            "throttle_seen": list(seen),
            "throttle_share": share,
        },
    }


def _file(path, cells):
    with open(path, "w") as f:
        json.dump(
            {
                "cells": [
                    {"server": s, "concurrency": c, "runs": [_run(t) for t in tps]}
                    for s, c, tps in cells
                ]
            },
            f,
        )


@pytest.fixture
def out(tmp_path):
    d = str(tmp_path)
    for o, k in (("vllm_first", 0.0), ("nanoserve_first", 1.0)):
        _file(
            os.path.join(d, f"headline_{o}.json"),
            [
                ("vllm/cuda", 8, [440 + k, 445, 442]),
                ("vllm/cuda", 32, [1040, 1075, 1070 + k]),
                (NS, 8, [410, 411, 412 + k]),
                (NS, 32, [1110, 1115 + k, 1118]),
            ],
        )
    blocks = {
        # config: (server, c8 runs a, c8 runs b, c32 runs a, c32 runs b)
        "full": (NS, [410, 411], [409, 410], [1110, 1112], [1108, 1110]),
        "no_prefix": (
            "nanoserve/paged_fused_graph_compiled",
            [364, 365],
            [363, 364],
            [790, 792],
            [789, 791],
        ),
        # within noise of full, and it moves differently in the two blocks
        "fused_attn": (NS, [411, 412], [407, 408], [1111, 1113], [1105, 1107]),
    }
    for n, (srv, a8, b8, a32, b32) in blocks.items():
        _file(os.path.join(d, f"ablate_{n}_a.json"), [(srv, 8, a8), (srv, 32, a32)])
        _file(os.path.join(d, f"ablate_{n}_b.json"), [(srv, 8, b8), (srv, 32, b32)])
    with open(os.path.join(d, "cuda.result.json"), "w") as f:
        json.dump({"rc": 0, "tail": "52 passed"}, f)
    return d


def test_headline_ratio_ranges_and_gpu(out):
    h = rs.build(out)["headline"]
    x = h["32"]["vllm_first"]
    assert x["ratio"] == pytest.approx(
        (1110 + 1115 + 1118) / 3 / ((1040 + 1075 + 1070) / 3)
    )
    assert x["apart"]
    # c8 nanoserve is behind, ranges apart
    assert h["8"]["nanoserve_first"]["ratio"] < 1 and h["8"]["nanoserve_first"]["apart"]
    g = x["nanoserve_prefix"]["gpu"]
    assert g == {
        "runs_sampled": 3,
        "sm_mhz_min": 1500,
        "sm_mhz_max": 1590,
        "sm_mhz_mean": 1545.0,
        # each run's lowest sample (1500) left out: (5 * 1545 - 1500) / 4
        "sm_mhz_mean_loaded": 1556.25,
        "power_w_mean": 60.0,
        "temp_c_max": 70.0,
        "throttle_seen": ["gpu_idle"],
        "runs_slowed": 0,
    }


def test_ablations_pool_both_blocks_and_compare_with_full(out):
    a = rs.build(out)["ablate"]
    assert set(a) == {"full", "no_prefix", "fused_attn"}
    full = a["full"]["32"]
    assert full["runs"] == 4 and "vs_full" not in full
    assert full["block_mean"] == {"a": 1111, "b": 1109}
    np = a["no_prefix"]["32"]["vs_full"]
    assert np["ratio"] == pytest.approx(790.5 / 1110)
    assert np["apart"] and np["same_sign_in_every_block"]
    fa = a["fused_attn"]["8"]["vs_full"]
    # block a above full, block b below: no consistent sign, ranges overlap
    assert not fa["apart"] and not fa["same_sign_in_every_block"]


def test_missing_cells_and_files_are_listed(out):
    os.remove(os.path.join(out, "headline_nanoserve_first.json"))
    os.remove(os.path.join(out, "ablate_no_prefix_b.json"))
    s = rs.build(out)
    assert set(s["missing"]) == {
        "headline_nanoserve_first c8",
        "headline_nanoserve_first c32",
        "ablate_no_prefix_b c8",
        "ablate_no_prefix_b c32",
    }
    assert "nanoserve_first" not in s["headline"]["32"]
    # one block left: pooled over it, and no claim about both blocks
    np = s["ablate"]["no_prefix"]["32"]
    assert np["runs"] == 2 and not np["vs_full"]["same_sign_in_every_block"]
    assert s["cuda"] == {"rc": 0, "tail": "52 passed"} and s["setup"] is None


def test_runs_without_gpu_samples_give_no_gpu_block():
    assert rs.gpu_during([{"tokens_per_s": 1.0}]) is None
    assert rs.gpu_during([{"tokens_per_s": 1.0, "gpu_during": None}]) is None


def test_main_writes_the_summary_and_prints_it(out, capsys):
    assert rs.main([out]) == 0
    with open(os.path.join(out, "summary.json")) as f:
        text = f.read()
    assert text.endswith("}\n")
    assert json.loads(text) == rs.build(out)
    printed = capsys.readouterr().out
    assert "headline c32 vllm_first: nanoserve+prefix / vLLM = " in printed
    assert "ablate no_prefix c32: 790.5 tok/s = 0.712 of full" in printed
    assert "(overlap)" in printed  # fused_attn at c8


def _texts(*per_run):
    """Runs whose samples carry these text hashes, by prompt id."""
    return [
        {"samples": [{"prompt_id": i, "text_sha": t} for i, t in enumerate(run)]}
        for run in per_run
    ]


def test_same_text_needs_one_text_across_every_run_of_both():
    a = _texts(["x", "y", "z"], ["x", "y", "q"])
    b = _texts(["x", "w", "z"], ["x", "w", "z"])
    # prompt 0 agrees everywhere; 1 differs between sides; 2 varies within a
    # prompts 0 and 2 still share a text across the sides
    assert rs.same_text(a, b) == {"prompts": 3, "same": 1, "overlap": 2}
    assert rs.same_text(a, []) == {"prompts": 0, "same": 0, "overlap": 0}
    # with itself: prompt 2 varies across a's runs
    assert rs.same_text(a, a) == {"prompts": 3, "same": 2, "overlap": 3}


def test_gpu_census_counts_idle_minima_and_single_uncapped_samples(tmp_path):
    def run(sm_min, n, share):
        return {
            "tokens_per_s": 1.0,
            "gpu_during": {
                "n": n,
                "sm_mhz_min": sm_min,
                "throttle_share": share,
                "throttle_seen": ["sw_power_cap"],
            },
        }

    d = {
        "cells": [
            {
                "server": "s",
                "concurrency": 8,
                "runs": [run(585.0, 10, 0.9), run(690.0, 10, 0.9), run(585.0, 10, 0.8)],
            }
        ]
    }
    (tmp_path / "x.json").write_text(json.dumps(d))
    # the run's own part record and the summary are not compare files
    (tmp_path / "x.result.json").write_text(json.dumps(d))
    (tmp_path / "summary.json").write_text(json.dumps(d))
    assert rs.gpu_census(str(tmp_path)) == {
        "runs": 3,
        "min_at_idle_clock": 2,
        "one_sample_not_slowed": 2,
        "slowed_by": ["sw_power_cap"],
    }


def test_fused_headline_is_read_when_present_and_never_missing(out):
    assert rs.build(out)["headline_fused"] == {}
    os.rename(
        os.path.join(out, "headline_vllm_first.json"),
        os.path.join(out, "headline_fused_vllm_first.json"),
    )
    s = rs.build(out)
    assert set(s["headline_fused"]["32"]) == {"vllm_first"}
    # the optional part's absent order is not reported missing
    assert not any(m.startswith("headline_fused") for m in s["missing"])
    assert "| 32 | vllm first, fused attention |" in rs.render_md(s)


def test_tables_render_and_fill_only_between_the_markers(out):
    s = rs.build(out)
    md = rs.render_md(s)
    assert "| 32 | vllm first | 1,114.3 (1,110.0-1,118.0) |" in md
    assert "| no_prefix | prefix cache off |" in md
    assert "0.712, apart in both blocks" in md
    assert "| 0.999, within noise |" in md  # fused_attn at c8
    assert "| fused_attn and full | " in md
    doc = f"before\n{rs.START}\nold\n{rs.END}\nafter\n"
    filled = rs.fill(doc, s)
    assert filled.startswith("before\n" + rs.START + "\n" + md)
    assert filled.endswith(rs.END + "\nafter\n") and "old" not in filled
    assert rs.fill(filled, s) == filled


def test_headline_latency_and_self_agreement(out):
    x = rs.build(out)["headline"]["32"]["vllm_first"]
    for side, runs in (
        ("nanoserve_prefix", [1110, 1115, 1118]),
        ("vllm", [1040, 1075, 1070]),
    ):
        t = x[side]["ttft_p50_ms"]
        assert t["mean"] == pytest.approx(sum(50_000 / v for v in runs) / 3)
        assert t["min"] == pytest.approx(50_000 / max(runs))
        assert x[side]["tpot_p50_ms"]["runs"] == 3
        # the fixtures carry no samples: nothing to agree on
        assert x[side]["self_text"] == {"prompts": 0, "same": 0, "overlap": 0}
    # nanoserve's 1110-1118 against vLLM's 1040-1075: ranges apart, so the
    # latencies derived from them are apart too
    assert x["latency_apart"] == {"ttft_p50_ms": True, "tpot_p50_ms": True}
    md = rs.render_md(rs.build(out))
    assert "| TTFT p50 ms, nanoserve | TTFT p50 ms, vLLM | TTFT ranges |" in md
    assert "| vLLM with itself, headline vllm first | 0 of 0 | - |" in md


def test_a_session_without_ablations_renders_no_empty_tables(out):
    for p in os.listdir(out):
        if p.startswith("ablate_"):
            os.remove(os.path.join(out, p))
    md = rs.render_md(rs.build(out))
    assert "| Configuration |" not in md
    assert "| Compared |" in md and "| Runs |" in md
    assert not md.endswith("\n\n")
    # an empty summary renders nothing at all
    assert rs.render_md({}) == "\n"


def test_fill_rewrites_only_the_named_block(out):
    s = rs.build(out)
    a, b = rs.markers(), rs.markers("other")
    doc = f"{a[0]}\nold a\n{a[1]}\n{b[0]}\nold b\n{b[1]}\n"
    filled = rs.fill(doc, s, "other")
    assert "old a" in filled and "old b" not in filled
    assert rs.fill(filled, s, "other") == filled


def test_short_fused_is_read_when_present_and_never_missing(out):
    assert rs.build(out)["short_fused"] == {}
    for o in ("vllm_first", "nanoserve_first"):
        os.rename(
            os.path.join(out, f"headline_{o}.json"),
            os.path.join(out, f"short_fused_{o}.json"),
        )
    s = rs.build(out)
    assert set(s["short_fused"]["8"]) == {"vllm_first", "nanoserve_first"}
    assert s["short_fused"]["32"]["vllm_first"]["apart"]
    assert not any(m.startswith("short_fused") for m in s["missing"])
    md = rs.render_md(s)
    assert "| 32 | nanoserve first, short prompts, fused attention |" in md
    assert "| vLLM and nanoserve, headline vllm first, short prompts, " in md


def test_the_tensor_core_parts_are_summarized_only_when_they_ran(out):
    assert "headline_tc" not in rs.build(out) and "short_tc" not in rs.build(out)
    for o in ("vllm_first", "nanoserve_first"):
        _file(
            os.path.join(out, f"headline_tc_{o}.json"),
            [("vllm/cuda", 8, [440, 441, 442]), ("vllm/cuda", 32, [1040, 1041, 1042]),
             (NS, 8, [430, 431, 432]), (NS, 32, [1030, 1031, 1032])],
        )  # fmt: skip
    s = rs.build(out)
    assert "short_tc" not in s
    h = s["headline_tc"]
    assert set(h) == {"8", "32"} and set(h["32"]) == {"vllm_first", "nanoserve_first"}
    assert h["32"]["vllm_first"]["ratio"] == pytest.approx(1031 / 1041)
