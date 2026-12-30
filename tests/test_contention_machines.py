"""The freelist contention figures come from runs that name their machine.

results/contention.txt, the first run, records no machine. The runs added on
2026-12-30 start with the CPU, the OS and the compiler
(scripts/contention_machine.sh); bench/contention_summary.py turns them into
results/contention_machines.json, which the README and docs/cpp.md quote.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from bench import contention_summary as cs

ROOT = Path(__file__).resolve().parent.parent
README = " ".join((ROOT / "README.md").read_text().split())
DOC = (ROOT / "docs" / "cpp.md").read_text()
SUMMARY = json.loads((ROOT / "results" / "contention_machines.json").read_text())
ARM = SUMMARY["machines"]["arm_neoverse_n2"]
X86 = SUMMARY["machines"]["x86_xeon_6975p"]


def floor1(x: float) -> str:
    return f"{int(x * 10 + 1e-9) / 10:.1f}"


def test_the_committed_summary_is_what_the_script_writes():
    assert cs.summarise() == SUMMARY
    assert cs.OUT.read_text() == json.dumps(SUMMARY, indent=1) + "\n"


def test_every_run_names_its_machine_and_has_every_cell():
    for key, files in cs.RUNS.items():
        m = SUMMARY["machines"][key]
        assert m["runs"] == 5 * len(files)
        assert sorted(m["threads"]) == ["1", "2", "4", "8"]
        for f in files:
            text = (ROOT / f).read_text()
            assert text.startswith("== machine\n"), f
            assert len(re.findall(r"(?m)^== run \d+", text)) == 5, f
            assert len(cs.ROW.findall(text)) == 20, f
            assert "-O3 -std=c++17 -pthread cpp/bench_contention.cpp" in text, f
    assert (ARM["model"], ARM["cpus"], ARM["threads_per_core"]) == ("Neoverse-N2", 4, 1)
    assert X86["model"] == "Intel(R) Xeon(R) 6975P-C"
    assert (X86["cpus"], X86["threads_per_core"], X86["cores_per_socket"]) == (4, 2, 2)


def test_the_first_run_records_no_machine():
    first = (ROOT / "results" / "contention.txt").read_text()
    assert not re.search(
        r"(?i)model name|cpu|apple|intel|xeon|neoverse|linux|darwin", first
    )
    assert "measured 365.5 against 68.0 at 8 threads" in README
    assert "The first run, on a machine it did not record," in README


def test_the_script_builds_the_bench_as_the_makefile_does():
    make = (ROOT / "Makefile").read_text()
    script = (ROOT / "scripts" / "contention_machine.sh").read_text()
    recipe = "c++ -O3 -std=c++17 -pthread cpp/bench_contention.cpp -o bench_contention"
    assert f"contention:\n\t{recipe}\n" in make
    assert f"\n{recipe}\n" in script


def test_the_lowest_ratio_uses_the_far_edge_of_each_printed_figure():
    for m in (ARM, X86):
        for cell in m["threads"].values():
            low = (cell["treiber"]["min"] - 0.05) / (cell["mutex"]["max"] + 0.05)
            assert cell["treiber_over_mutex_lowest"] == low
            assert low < cell["treiber"]["min"] / cell["mutex"]["max"]
    # a summary that paired each run's own figures would be higher
    assert ARM["threads"]["4"]["treiber_over_mutex_lowest"] < 116.2 / 10.3


def test_the_readme_bullet_states_the_arm_cells_and_both_ratios():
    c1, c4 = ARM["threads"]["1"], ARM["threads"]["4"]
    assert (
        "On a GitHub-hosted ARM runner (Neoverse-N2, 4 cores, one thread per core), "
        f"over {ARM['runs']} runs at 4 threads, a Treiber stack with backoff held "
        f"{c4['treiber']['min']} to {c4['treiber']['max']} Mops/s against a mutex "
        f"freelist's {c4['mutex']['min']} to {c4['mutex']['max']}, at least "
        f"{floor1(c4['treiber_over_mutex_lowest'])} times it. The naive CAS loop it "
        f"replaced fell from {c1['naive_cas']['min']} to {c1['naive_cas']['max']} "
        f"Mops/s at one thread to {c4['naive_cas']['min']} to {c4['naive_cas']['max']} "
        "at 4"
    ) in README
    assert X86["runs"] == 10 and len(cs.RUNS["x86_xeon_6975p"]) == 2
    for f in cs.RUNS["x86_xeon_6975p"]:
        assert len(cs.rows((ROOT / f).read_text())) == 5
    assert (
        "On two x86 runners of one model (Xeon 6975P-C, 2 cores, 4 hyperthreads), five "
        "runs on each, the Treiber stack held at least "
        f"{floor1(X86['threads']['4']['treiber_over_mutex_lowest'])} times the mutex "
        "freelist"
    ) in README
    # every run, not only the range: the stack is ahead of the mutex list in each
    for key, files in cs.RUNS.items():
        for f in files:
            for run in cs.rows((ROOT / f).read_text()):
                for t in (2, 4, 8):
                    assert run[t][2] > 8 * run[t][0], (f, t)


def test_the_doc_table_is_the_summary():
    assert "\n### 2026-12-30: the bench on machines that name themselves\n" in DOC
    for m, name in (
        (ARM, "ARM, Neoverse-N2, 4 cores"),
        (X86, "x86, Xeon 6975P-C, 2 cores × 2"),
    ):
        for t, c in m["threads"].items():
            row = (
                f"| {name} | {t} | {c['mutex']['min']} to {c['mutex']['max']} | "
                f"{c['naive_cas']['min']} to {c['naive_cas']['max']} | "
                f"{c['treiber']['min']} to {c['treiber']['max']} | "
                f"{floor1(c['treiber_over_mutex_lowest'])}x |"
            )
            assert row in DOC, row


def test_the_doc_notes_hold_in_every_cell():
    flat = " ".join(DOC.split())
    for m, pct in ((ARM, "7.1"), (X86, "14.4")):
        one = m["threads"]["1"]["treiber"]["max"] + 0.05
        low = min(c["treiber"]["min"] for c in m["threads"].values()) - 0.05
        drop = 100 * (1 - low / one)
        assert f"{int(drop * 10 + 1) / 10:.1f}" == pct  # rounded up, one decimal
    assert (
        "within 7.1% of its one-thread figure on ARM and within 14.4% on x86 (its "
        "lowest printed figure at the lower edge of its rounding against its highest "
        "one-thread figure at the upper edge)"
    ) in flat
    worst = max(m["threads"][t]["mutex"]["max"] for m in (ARM, X86) for t in "248")
    assert worst == 13.2
    assert "the mutex list falls to 13.2 Mops/s or less at 2 threads and above" in flat
    first = (ROOT / "results" / "contention.txt").read_text()
    held = [float(x) for x in re.findall(r"(?m)^\s+[248]\s+([\d.]+)", first)]
    assert min(held) == 68.0 and "where the first run's held 68.0 or more" in flat
    for m in (ARM, X86):
        assert (
            "Ubuntu 24.04" in m["os"] and "13.3.0" in m["compiler"] and m["cpus"] == 4
        )
    assert "4-CPU virtual machines on Ubuntu 24.04 with GCC 13.3" in flat


def _copy_runs(tmp_path):
    for files in cs.RUNS.values():
        for f in files:
            dst = tmp_path / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text((ROOT / f).read_text())


def test_files_that_name_different_machines_are_not_pooled(tmp_path):
    import pytest

    _copy_runs(tmp_path)
    assert cs.summarise(root=tmp_path) == SUMMARY
    f = tmp_path / cs.RUNS["x86_xeon_6975p"][1]
    f.write_text(f.read_text().replace("Xeon(R) 6975P-C", "Xeon(R) 8488C"))
    with pytest.raises(ValueError, match="name different machines"):
        cs.summarise(root=tmp_path)


def test_a_run_missing_a_thread_row_is_refused(tmp_path):
    import pytest

    _copy_runs(tmp_path)
    f = tmp_path / cs.RUNS["arm_neoverse_n2"][0]
    text = f.read_text()
    i = text.index("== run 3")
    row = re.search(r"(?m)^\s+8\s+[\d.]+\s+[\d.]+\s+[\d.]+\s*\n", text[i:])
    f.write_text(text[: i + row.start()] + text[i + row.end() :])
    with pytest.raises(ValueError, match="missing a thread count"):
        cs.summarise(root=tmp_path)


def test_check_refuses_a_stale_or_missing_summary(tmp_path, monkeypatch):
    committed = (ROOT / "results" / "contention_machines.json").read_text()
    out = tmp_path / "contention_machines.json"
    monkeypatch.setattr(cs, "OUT", out)
    assert cs.main(["--check"]) == 1  # missing
    out.write_text(committed)
    assert cs.main(["--check"]) == 0
    out.write_text(committed.replace('"min": 116.2', '"min": 116.3'))
    assert cs.main(["--check"]) == 1  # stale
    assert cs.main([]) == 0 and cs.main(["--check"]) == 0  # rewritten
    assert out.read_text() == committed
