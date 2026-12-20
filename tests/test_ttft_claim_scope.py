"""The README's time-to-first-token win over vLLM holds with vLLM's prefix
cache off (or on a prompt's first sight) only. With its cache on, vLLM
answers repeated prompts sooner. Every row that states the win must say so
and carry the cache-on figure beside it."""

from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
SUMMARY = json.loads((ROOT / "results" / "ttft_t4_kaggle_summary.json").read_text())


def _row(marker: str) -> str:
    rows = [ln for ln in README.splitlines() if ln.startswith("|") and marker in ln]
    assert len(rows) == 1, marker
    return rows[0]


def test_the_admit_fix_row_is_scoped_to_vllm_cache_off():
    c1 = SUMMARY["served"]["c1"]
    ours = c1["nanoserve"]["ttft_ms_warm_mean"]
    off = c1["vllm_nopc"]["ttft_ms_warm_mean"]
    on = c1["vllm_pc"]["ttft_ms_warm_mean"]
    row = _row(f"**{ours:.1f} ms")
    pct = round(100 * (1 - ours / off))
    assert f"**{ours:.1f} ms, {pct}% lower than vLLM with its cache off**" in row
    assert (
        f"vLLM: {off:.1f} ms; with its prefix cache on, on repeated prompts, {on:.1f} ms"
        in row
    )
    assert "vLLM's first token comes sooner" in row
    assert on < ours < off


def test_the_first_sight_row_names_vllms_cache():
    row = _row("on prompts neither server has seen")
    assert (
        "with its prefix cache on, which cannot help on a prompt's first sight" in row
    )
    assert "likely answers from that cache, in 44.7 ms" in row


def test_no_other_line_states_the_win_unscoped():
    for ln in README.splitlines():
        if "29%" in ln:
            assert "cache off" in ln, ln
