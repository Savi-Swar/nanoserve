"""bench.fill_readme: the README benchmark block is generated, never typed."""

from __future__ import annotations

import json

import pytest

from bench import fill_readme


def _run(tps: list[float], ttft: float, load: float = 1.5) -> list[dict]:
    return [
        {
            "run": i,
            "tokens_per_s": t,
            "ttft_p50_ms": ttft,
            "load_1m_before": load,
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
TABLE = "| concurrency | server |\n|---|---|\n| 1 | a |\n\nNoise floor: 5%.\n"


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
    assert "| 1 | a |" in out and "Noise floor: 5%." in out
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
