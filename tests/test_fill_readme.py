"""bench.fill_readme: the README benchmark block is generated, never typed."""

from __future__ import annotations

import json

import pytest

from bench import fill_readme
from tests.test_readme_numbers import ROOT


def _run(tps: list[float], ttft: float, load: float = 1.5) -> list[dict]:
    return [
        {
            "run": i,
            "tokens_per_s": t,
            "ttft_p50_ms": ttft,
            "ttft_p99_ms": ttft * 1.5,
            "tpot_p50_ms": 1000.0 / t,
            "load_1m_before": load,
            "swap_used_mb": 1024.0,
        }
        for i, t in enumerate(tps)
    ]


def _compare_json() -> dict:
    return {
        "environment": {
            "chip": "Apple M4",
            "cores": "10",
            "memory_gb": 16.0,
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "max_tokens": 128,
            "llama_cpp": "version: 1.1.0 (build 12774, commit 171527522)",
            "date": "2026-12-03T09:00-05:00",
        },
        "args": {"runs": 3},
        "reference": "llama.cpp/metal",
        "cells": [
            {
                "server": "llama.cpp/metal",
                "concurrency": 1,
                "runs": _run([30.0, 32.0, 34.0], 45.0),
            },
            {
                "server": "nanoserve/paged",
                "concurrency": 1,
                "runs": _run([23.0, 24.0, 25.0], 90.0),
            },
            {
                "server": "llama.cpp/metal",
                "concurrency": 8,
                "runs": _run([200.0, 210.0, 220.0], 300.0),
            },
            {
                "server": "nanoserve/paged",
                "concurrency": 8,
                "runs": _run([205.0, 210.0, 215.0], 600.0, load=3.2),
            },
        ],
    }


README = "# x\n\nintro\n\n<!-- compare:start -->\nold\n<!-- compare:end -->\n\ntail\n"
TABLE = (
    "| concurrency | server |\n|---|---|\n| 1 | a |\n\n"
    "Noise floor: the reference against itself spreads up to 5.0% of its mean.\n"
)


def _write(tmp_path, md=TABLE, readme=README, data=None):
    (tmp_path / "compare.json").write_text(json.dumps(data or _compare_json()))
    (tmp_path / "compare.md").write_text(md)
    (tmp_path / "README.md").write_text(readme)
    return [
        "--json",
        str(tmp_path / "compare.json"),
        "--md",
        str(tmp_path / "compare.md"),
        "--readme",
        str(tmp_path / "README.md"),
    ]


def test_headline_states_workload_fraction_date_and_load():
    h = fill_readme.headline(_compare_json(), "2026-12-03 09:00")
    assert "2026-12-03 09:00" in h
    assert "load average at most 3.2 on 10 cores" in h
    assert "Qwen/Qwen2.5-1.5B-Instruct" in h and "128-token" in h
    assert "75% at concurrency 1" in h
    # ranges 205-215 vs 200-220 overlap: the ratio must say so
    assert "100% (within noise) at concurrency 8" in h
    assert "llama.cpp 1.1.0 build 12774" in h
    assert "90 ms against 45 ms at concurrency 1" in h


def test_block_replaces_only_between_markers(tmp_path):
    args = _write(tmp_path)
    assert fill_readme.main(args) == 0
    out = (tmp_path / "README.md").read_text()
    assert out.startswith(
        "# x\n\nintro\n\n<!-- compare:start -->\n<!-- prettier-ignore-start -->\n\n**Headline ("
    )
    # the table is rendered from compare.json; the notes come from compare.md
    assert "| 1 | llama.cpp/metal | 32.0 (30.0–34.0) | 45 | 67 |" in out
    assert "| 1 | a |" not in out and "Noise floor: the reference against" in out
    assert out.endswith(
        "\n\n<!-- prettier-ignore-end -->\n<!-- compare:end -->\n\ntail\n"
    )
    assert "old" not in out
    # a second pass is a no-op and --check passes
    assert fill_readme.main(args) == 0
    assert fill_readme.main(args + ["--check"]) == 0


def test_check_reports_stale_without_writing(tmp_path):
    args = _write(tmp_path)
    assert fill_readme.main(args + ["--check"]) == 1
    assert "old" in (tmp_path / "README.md").read_text()


def test_contended_results_are_refused(tmp_path):
    args = _write(tmp_path, md=TABLE + "CONTENTION: 3 run(s) ...\n")
    assert fill_readme.main(args) == 2
    assert "old" in (tmp_path / "README.md").read_text()


def test_missing_markers_is_an_error(tmp_path):
    args = _write(tmp_path, readme="# no markers\n")
    assert fill_readme.main(args) == 2


def test_date_falls_back_to_file_mtime(tmp_path):
    data = _compare_json()
    del data["environment"]["date"]
    args = _write(tmp_path, data=data)
    assert fill_readme.main(args) == 0
    out = (tmp_path / "README.md").read_text()
    assert "**Headline (20" in out


@pytest.mark.parametrize(
    "raw,want",
    [
        (
            "version: 1.1.0 (build 12774, commit 171527522)",
            "llama.cpp 1.1.0 build 12774",
        ),
        ("version: 2.0.0", "llama.cpp 2.0.0"),
    ],
)
def test_llama_version(raw, want):
    assert fill_readme.llama_version(raw) == want


def test_missing_results_require_the_pending_block(tmp_path):
    args = _write(tmp_path)
    (tmp_path / "compare.json").unlink()
    # the README still holds an old table: stale against "no results"
    assert fill_readme.main(args + ["--check"]) == 1
    assert fill_readme.main(args) == 0
    out = (tmp_path / "README.md").read_text()
    assert fill_readme.PENDING in out and "| 1 | a |" not in out
    assert fill_readme.main(args + ["--check"]) == 0


def test_the_table_rounds_against_nanoserve():
    d = _compare_json()
    d["cells"][0]["runs"] = _run([31.44, 31.46], 45.96)  # llama.cpp at 1
    d["cells"][1]["runs"] = _run([23.86, 23.88], 98.04)  # nanoserve at 1
    rows = fill_readme.table(d).splitlines()
    ref = next(r for r in rows if r.startswith("| 1 | llama.cpp"))
    ours = next(r for r in rows if r.startswith("| 1 | nanoserve"))
    # reference: tokens/s up, latency down; ours: tokens/s down, latency up
    assert "| 31.5 (31.5–31.5) | 45 | 68 |" in ref  # 68.94 down

    assert "| 23.8 (23.8–23.8) |" in ours and ours.split(" | ")[3].startswith("99")
    # 23.87 / 31.45 = 75.9%: rounded down
    assert ours.endswith(" 75% |")


@pytest.mark.parametrize(
    ("value", "nd", "way", "text"),
    [(1.1096, 2, "down", "1.10"), (1.1001, 2, "up", "1.11"), (45.96, 0, "down", "45"),
     (98.04, 0, "up", "99"), (0.1 + 0.2, 1, "up", "0.3")],
)  # fmt: skip
def test_directed(value, nd, way, text):
    assert fill_readme.directed(value, nd, way) == text


def test_the_notes_round_at_most_figures_up():
    d = _compare_json()
    md = (
        "| x |\n\nNoise floor: the reference against itself spreads up to 13.3% of"
        " its mean.\nMachine was quiet: every run started with a 1-minute load"
        " average at or below 4 (max 1.5) and (swap used at most 1.0 GB).\n"
    )
    for c in d["cells"]:
        for r in c["runs"]:
            r["swap_used_mb"] = 1024.0 * 1.01
            r["load_1m_before"] = 1.51
    out = fill_readme.notes(d, md)
    assert "(max 1.6)" in out and "swap used at most 1.1 GB" in out
    # llama.cpp's worst spread: (34 - 30) / 32 at 1, (220 - 200) / 210 at 8
    assert "spreads up to 12.5%" in out


def test_the_notes_fail_when_compare_md_changes_its_wording():
    d = json.loads((ROOT / "results/compare.json").read_text())
    md = (ROOT / "results/compare.md").read_text()
    assert fill_readme.notes(d, md)
    with pytest.raises(ValueError, match="swap used at most"):
        fill_readme.notes(d, md.replace("swap used at most", "swap peaked at"))
