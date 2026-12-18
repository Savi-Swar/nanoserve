"""The gemv-c1 scorer's gate and table checks, row by row (Verifier 2's
surviving mutants on PR 97): an off row that applied anything, a gate
missing a batch, and a table with entries but no modules."""

from __future__ import annotations

import copy

import pytest

from tests.test_gemv_c1 import OFF, ON, _gate, _score

TABLE_NO_MODULES = ON | {"gemv_modules": 0}
MODULES_NO_TABLE = ON | {"gemv_table_entries": 0}


@pytest.mark.parametrize(
    "applied",
    [ON, OFF | {"merged_groups": 2}, OFF | {"gemv_modules": 3},
     OFF | {"gemv_table_entries": 13}],
)  # fmt: skip
def test_an_off_gate_row_that_applied_anything_fails_the_gate(tmp_path, applied):
    g, rc = _gate()
    g["results"][2]["variants"]["off"]["decode_gemm"] = applied
    s = _score(tmp_path, gate=(g, rc))
    assert not s["items"]["2"]["hit"]
    assert s["row"] == {"row": "void", "why": "the run or the gate"}


@pytest.mark.parametrize("drop", [0, 3])
def test_a_gate_missing_a_batch_fails(tmp_path, drop):
    g, rc = _gate()
    g = copy.deepcopy(g)
    del g["results"][drop]
    s = _score(tmp_path, gate=(g, rc))
    assert not s["items"]["2"]["hit"]
    assert s["row"] == {"row": "void", "why": "the run or the gate"}


def test_a_gate_with_a_batch_twice_fails(tmp_path):
    g, rc = _gate()
    g["results"][3] = copy.deepcopy(g["results"][2])
    assert not _score(tmp_path, gate=(g, rc))["items"]["2"]["hit"]


@pytest.mark.parametrize("half", [TABLE_NO_MODULES, MODULES_NO_TABLE])
def test_a_gemv_gate_row_needs_both_entries_and_modules(tmp_path, half):
    g, rc = _gate()
    g["results"][0]["variants"]["gemv"]["decode_gemm"] = half
    assert not _score(tmp_path, gate=(g, rc))["items"]["2"]["hit"]


@pytest.mark.parametrize("half", [TABLE_NO_MODULES, MODULES_NO_TABLE])
def test_a_served_table_needs_both_entries_and_modules(tmp_path, half):
    s = _score(
        tmp_path,
        info=lambda c, o, n: {"decode_gemm": half} if (c, o, n) == (1, "vllm_first", "gemv") else None,
    )  # fmt: skip
    assert not s["items"]["1"]["hit"]
    assert s["row"] == {"row": "void", "why": "the run or the gate"}


def test_the_unbroken_fixture_still_passes(tmp_path):
    s = _score(tmp_path)
    assert s["items"]["1"]["hit"] and s["items"]["2"]["hit"]
