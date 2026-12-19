"""The T4 skinny-GEMM table as the default (docs/gemv_default.md): which
device gets it, how NANOSERVE_GEMV_TABLE turns it off or overrides it, the
runners it stays off for, and the token gate behind it, which ran this
exact table on a T4 at every batch the default serves at c1 to c8."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess

import pytest
import torch

from server import decode_gemm
from server.kernels import skinny_gemm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T4_TABLE = os.path.join(ROOT, "results", "gemv_dispatch_t4.json")
GATE = os.path.join(ROOT, "results", "gemv_c1", "session", "gemv_gate.json")
# the table the 12-18 gate and session ran (git blob, results/gemv_c1/)
T4_TABLE_BLOB = "22b0fa19e1377537c5c629045bbfbd629fa4ffe5"
# sha256-16 of the committed gate file
GATE_SHA16 = "d6184edc734b9639"


@pytest.mark.parametrize(
    "value,want",
    [(None, None), ("0", None), ("off", None), ("", None), ("false", None),
     (" OFF ", None), ("no", None), ("/x/table.json", "/x/table.json")],
)  # fmt: skip
def test_the_variable(monkeypatch, value, want):
    monkeypatch.delenv("NANOSERVE_GEMV_TABLE", raising=False)
    if value is not None:
        monkeypatch.setenv("NANOSERVE_GEMV_TABLE", value)
    assert skinny_gemm.table_path_from_env() == want
    assert skinny_gemm.env_unset() == (value is None)


def test_only_a_t4_at_sm75_has_a_default():
    assert skinny_gemm.default_table("Tesla T4", (7, 5)) == T4_TABLE
    assert skinny_gemm.DEFAULT_TABLES == {("Tesla T4", (7, 5)): T4_TABLE}
    for name, cap in [
        ("Tesla T4", (8, 0)),
        ("NVIDIA L4", (8, 9)),
        ("NVIDIA A100-SXM4-40GB", (8, 0)),
        ("NVIDIA GeForce RTX 2080 Ti", (7, 5)),
    ]:
        assert skinny_gemm.default_table(name, cap) is None


def test_a_missing_file_is_no_default(monkeypatch):
    monkeypatch.setattr(
        skinny_gemm, "DEFAULT_TABLES", {("Tesla T4", (7, 5)): "/nonexistent.json"}
    )
    assert skinny_gemm.default_table("Tesla T4", (7, 5)) is None


class _Runner:
    def __init__(self, device="cuda:0", **kw):
        self.device = device
        self.tp = kw.get("tp")
        self.lora = kw.get("lora")
        self.pipeline = kw.get("pipeline", False)


@pytest.fixture
def t4(monkeypatch):
    monkeypatch.setattr(skinny_gemm, "HAS_TRITON", True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d=None: "Tesla T4")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (7, 5))


def test_a_t4_runner_gets_the_table(t4):
    h = decode_gemm.DecodeGemm(None)
    assert decode_gemm._default_table(_Runner(), h) == T4_TABLE
    assert h.notes == []


@pytest.mark.parametrize(
    "kw,note",
    [({"tp": object()}, "gemv default off: tensor parallel"),
     ({"lora": object()}, "gemv default off: LoRA adapters"),
     ({"pipeline": True}, "gemv default off: pipeline-sharded model")],
)  # fmt: skip
def test_the_default_stays_off_for(t4, kw, note):
    h = decode_gemm.DecodeGemm(None)
    assert decode_gemm._default_table(_Runner(**kw), h) is None
    assert h.notes == [note]


def test_no_default_off_cuda(t4):
    assert (
        decode_gemm._default_table(_Runner("cpu"), decode_gemm.DecodeGemm(None)) is None
    )
    assert (
        decode_gemm._default_table(_Runner("mps"), decode_gemm.DecodeGemm(None)) is None
    )


def test_no_default_on_another_gpu(monkeypatch, t4):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda d=None: "NVIDIA L4")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: (8, 9))
    assert decode_gemm._default_table(_Runner(), decode_gemm.DecodeGemm(None)) is None


def test_a_table_for_another_model_matches_nothing():
    from tests.tiny import tiny_runner

    entries = skinny_gemm.load_table(T4_TABLE, "Tesla T4")
    assert entries
    # the tiny Qwen2 has none of Qwen2.5-1.5B's projection shapes
    assert decode_gemm._model_entries(tiny_runner().model, entries) == {}
    lin = torch.nn.Linear(1536, 151936, bias=False, device="meta")
    assert decode_gemm._model_entries(lin, entries)


def test_apply_on_cpu_reports_no_table(monkeypatch):
    from tests.tiny import tiny_runner

    monkeypatch.delenv("NANOSERVE_GEMV_TABLE", raising=False)
    h = decode_gemm.apply(tiny_runner())
    assert h.report()["gemv_table_entries"] == 0
    assert h.report()["gemv_table_default"] is False


def test_the_default_table_is_the_one_the_gate_ran():
    blob = subprocess.run(
        ["git", "hash-object", T4_TABLE], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    assert blob == T4_TABLE_BLOB
    with open(T4_TABLE) as f:
        assert json.load(f)["device"] == "Tesla T4"


def test_the_token_gate():
    """The 12-18 gate: the default engine on a T4 with this table against
    the same engine without it, in process, Qwen2.5-1.5B-Instruct, 128
    tokens, batches 1, 2, 4 and 8: every row identical token for token."""
    with open(GATE) as f:
        g = json.load(f)
    assert g["gpu"] == "Tesla T4"
    assert g["args"]["engine"] == "paged_fused_graph_compiled"
    assert g["args"]["gemv_table"] == "results/gemv_dispatch_t4.json"
    assert g["args"]["max_tokens"] == 128
    assert sorted(r["batch"] for r in g["results"]) == [1, 2, 4, 8]
    for r in g["results"]:
        v = r["variants"]["gemv"]
        assert v["vs_off"]["rows"] == r["batch"]
        assert v["vs_off"]["rows_token_exact"] == r["batch"]
        assert v["vs_off"]["first_divergence"] is None
        assert v["decode_gemm"]["gemv_table_entries"] == 13
        assert v["decode_gemm"]["gemv_modules"] == 197
        assert r["variants"]["off"]["decode_gemm"]["gemv_table_entries"] == 0
    digest = hashlib.sha256(open(GATE, "rb").read()).hexdigest()[:16]
    assert digest == GATE_SHA16


class _HeadModel(torch.nn.Module):
    """A model whose only projection is Qwen2.5-1.5B's lm_head shape, on the
    meta device: no memory, and a table shape apply() can match."""

    def __init__(self):
        super().__init__()
        self.lm_head = torch.nn.Linear(1536, 151936, bias=False, device="meta")


def _apply_on_t4(monkeypatch, model, env=None, gemv=None):
    monkeypatch.delenv("NANOSERVE_GEMV_TABLE", raising=False)
    if env is not None:
        monkeypatch.setenv("NANOSERVE_GEMV_TABLE", env)
    monkeypatch.setattr(decode_gemm, "warm", lambda m: None)
    r = _Runner()
    r.model = model
    h = decode_gemm.apply(r, merge=False, gemv=gemv)
    rep = h.report()
    h.undo()
    assert skinny_gemm.table() == {}
    return rep


def test_apply_on_a_t4_with_the_variable_unset_loads_the_default(monkeypatch, t4):
    rep = _apply_on_t4(monkeypatch, _HeadModel())
    assert rep["gemv_table_entries"] == 13
    assert rep["gemv_modules"] == 1
    assert rep["gemv_table_default"] is True
    assert rep["notes"] == []


@pytest.mark.parametrize("off", ["0", "off", ""])
def test_apply_on_a_t4_with_the_variable_off_loads_nothing(monkeypatch, t4, off):
    rep = _apply_on_t4(monkeypatch, _HeadModel(), env=off)
    assert rep["gemv_table_entries"] == 0
    assert rep["gemv_modules"] == 0
    assert rep["gemv_table_default"] is False


def test_apply_on_a_t4_with_a_model_of_other_shapes_stays_off(monkeypatch, t4):
    from tests.tiny import tiny_runner

    rep = _apply_on_t4(monkeypatch, tiny_runner().model)
    assert rep["gemv_table_entries"] == 0
    assert rep["gemv_modules"] == 0
    assert rep["gemv_table_default"] is False
    assert rep["notes"] == ["gemv default off: no table shape in this model"]


def test_apply_on_a_t4_with_a_named_table_is_not_the_default(monkeypatch, t4):
    # a named table loads whole, matched or not, as before the default
    from tests.tiny import tiny_runner

    for kw in ({"env": T4_TABLE}, {"gemv": T4_TABLE}):
        rep = _apply_on_t4(monkeypatch, tiny_runner().model, **kw)
        assert rep["gemv_table_entries"] == 13
        assert rep["gemv_table_default"] is False
        assert rep["notes"] == []
