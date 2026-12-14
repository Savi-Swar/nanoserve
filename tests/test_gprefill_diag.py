"""bench.gprefill_diag (docs/gprefill_default.md, the diagnostic after the
failed gate): the padded mode of the switch, the recorder, the per-row
comparison, the verdict's rules, and one cell on the tiny model."""

from __future__ import annotations

import pytest
import torch

VAR = "NANOSERVE_GRAPH_PREFILL"


@pytest.mark.parametrize(
    ("value", "default", "mode"),
    [(None, True, "capture"), (None, False, None), ("0", True, None),
     ("1", False, "capture"), ("padded", False, "padded"), ("padded", True, "padded")],
)  # fmt: skip
def test_the_padded_mode(monkeypatch, value, default, mode):
    from server.paged_exec import graph_prefill_enabled, graph_prefill_mode

    if value is None:
        monkeypatch.delenv(VAR, raising=False)
    else:
        monkeypatch.setenv(VAR, value)
    assert graph_prefill_mode(default) == mode
    assert graph_prefill_enabled(default) is (mode is not None)


def test_ulp16_is_fp16_spacing():
    import numpy as np

    from bench.gprefill_diag import ulp16

    for x in (0.7, 1.0, 1.5, 17.25, 31.9, 32.0, -45.0, 1000.0):
        assert ulp16(x) == float(np.spacing(np.float16(abs(x))))


class _R:
    def __init__(self, rid, n):
        self.id, self.output_tokens = rid, [0] * n


def test_the_recorder_reads_top_two_admissions_and_diffs():
    from bench.gprefill_diag import Recorder

    ref = Recorder(store=True, ref=None)
    s = ref.wrap(lambda lg, rs: lg.argmax(-1))
    lg = torch.tensor([[1.0, 3.0, 2.0], [5.0, 4.0, 0.0]], dtype=torch.float16)
    s(lg, [_R(0, 0), _R(1, 0)])
    s(lg[:1], [_R(0, 1)])
    assert ref.admissions == [2]
    assert ref.top[(0, 0)] == (1, 3.0, 2, 2.0, 1) and ref.top[(1, 0)] == (
        0,
        5.0,
        1,
        4.0,
        0,
    )
    assert set(ref.full) == {(0, 0), (1, 0), (0, 1)}
    other = Recorder(store=False, ref=ref.full)
    s2 = other.wrap(lambda lg, rs: lg.argmax(-1))
    s2(lg + torch.tensor([[0.0, 0.0, 0.5], [0.0, -0.25, 0.0]], dtype=torch.float16),
       [_R(0, 0), _R(1, 0)])  # fmt: skip
    assert other.diff == {(0, 0): 0.5, (1, 0): 0.25} and not other.full


def _recs(tops):
    from bench.gprefill_diag import Recorder

    r = Recorder(store=False, ref=None)
    r.top = tops
    return r


def test_compare_reports_the_flip_margin_in_ulps_and_the_drift_before_it():
    from bench.gprefill_diag import compare

    toks = {"eager": [[1, 2, 3], [4, 5, 6]], "captured": [[1, 2, 3], [4, 9, 6]]}
    e = _recs({(1, 1): (5, 20.0, 9, 19.9375)})
    c = _recs({(1, 1): (9, 20.0, 5, 19.96875)})
    c.diff = {(1, 0): 0.0078125, (1, 1): 0.0625, (0, 0): 1.0}
    got = compare(toks, {"eager": e, "captured": c}, "captured", "eager")
    assert got["rows_differ"] == 1
    (row,) = got["rows"]
    assert row["row"] == 1 and row["step"] == 1
    assert (row["ref_token"], row["token"]) == (5, 9)
    # fp16 spacing at 20 is 1/64: a margin of 0.0625 is 4 ulps
    assert row["ref_margin_ulps"] == pytest.approx(4.0)
    assert row["arm_margin_ulps"] == pytest.approx(2.0)
    assert row["eager_diff_max_before"] == 0.0078125 and row["eager_diff_at"] == 0.0625


def _cell(repeat=0, cvp=0, margins=(2.0,), same=True, mismatched=0):
    def pair(n, rows=()):
        return {"rows_differ": n, "rows": list(rows)}

    return {
        "same_admissions": same,
        "arms": {
            "eager": {"aligned": {"steps": 9, "mismatched": 0}},
            "captured": {"aligned": {"steps": 9, "mismatched": mismatched}},
        },  # fmt: skip
        "pairs": {
            "eager_repeat": pair(repeat),
            "captured_vs_padded": pair(cvp),
            "captured": pair(len(margins), [{"ref_margin_ulps": m} for m in margins]),
        },
    }


@pytest.mark.parametrize(
    ("cells", "reading"),
    [
        (
            [_cell(), _cell(margins=(8.0, 0.5))],
            "capture exact; flips are padding's rounding",
        ),
        ([_cell(), _cell(cvp=1)], "capture bug: captured differs from padded eager"),
        ([_cell(same=False)], "capture bug: captured differs from padded eager"),
        ([_cell(margins=(8.01,))], "large-margin flip"),
        ([_cell(margins=(None,))], "large-margin flip"),
        ([_cell(repeat=1)], "inconclusive: eager is not repeatable"),
        (
            [_cell(mismatched=1)],
            "inconclusive: the recorder's steps are not the tokens'",
        ),
        (
            [_cell(mismatched=1, margins=(99.0,))],
            "inconclusive: the recorder's steps are not the tokens'",
        ),
    ],
)
def test_the_verdict_rules(cells, reading):
    from bench.gprefill_diag import verdict

    assert verdict(cells)["reading"] == reading


def test_a_cell_on_the_tiny_model_runs_every_arm():
    """Off CUDA nothing is captured or padded, so all four builds are the
    eager path: no row differs and the logits match exactly."""
    from bench.gprefill_diag import ARMS, diag_cell
    from server.engine import ENGINES
    from tests.tiny import tiny_runner

    r = tiny_runner()
    prompts = [r.encode(p) for p in ("hello there", "a b c", "xyz", "the end")]
    cell = diag_cell(r, ENGINES["paged_fused_graph"], prompts, 2, 8)
    assert set(cell["arms"]) == {n for n, _ in ARMS}
    assert all(p["rows_differ"] == 0 for p in cell["pairs"].values())
    assert cell["eager_diff_max"] == {
        "eager_repeat": 0.0,
        "captured": 0.0,
        "padded": 0.0,
    }
    assert cell["arms"]["eager"]["admissions"] and cell["same_admissions"]
    # the real engine's samples line up with its tokens in every build
    for arm in cell["arms"].values():
        assert arm["aligned"]["steps"] == sum(map(len, cell["tokens"]["eager"]))
        assert arm["aligned"]["mismatched"] == 0
    import os

    assert VAR not in os.environ or os.environ[VAR] != "padded"


def test_the_part_runs_the_diagnostic(tmp_path):
    from tests.test_gprefill_default import _repro

    res = _repro("gp_diag", tmp_path)
    ((name, cmd),) = res["profiles"]
    assert name == "gp_diag" and res["compares"] == []
    assert "-m bench.gprefill_diag " in cmd and "--max-tokens 128" in cmd
    assert cmd.endswith("/gp_diag.json")


def test_the_wrapper_has_a_diag_mode(monkeypatch):
    import importlib.util

    from tests.test_gprefill_default import ROOT

    monkeypatch.setenv("NANOSERVE_GP_MODE", "diag")
    spec = importlib.util.spec_from_file_location(
        "t4_gp_diag", ROOT / "scripts" / "t4_gprefill_default.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.PARTS == "gp_diag" and m.OUT.endswith("t4_gprefill_diag_out")


def test_the_gate_addendum_is_frozen_and_the_plan_follows_it():
    import subprocess

    from tests.test_gprefill_default import ROOT

    pushed = subprocess.run(
        ["git", "show", "3c49c015d00563557ee7aca2a0469804405f1ccf:docs/gprefill_default.md"],
        cwd=ROOT, capture_output=True,
    ).stdout  # fmt: skip
    raw = (ROOT / "docs" / "gprefill_default.md").read_bytes()
    assert len(pushed) > 10_000 and raw.startswith(pushed)
    assert raw[len(pushed) :].startswith(
        b"\n## 2026-12-14: the diagnostic, planned before it runs\n"
    )


def test_the_plan_states_the_diagnostics_constants():
    from bench.gprefill_diag import ARMS, SMALL_MARGIN_ULPS, ulp16
    from tests.test_gprefill_default import _doc

    d = _doc()
    plan = d[d.index("the diagnostic, planned before it runs") :]
    assert [n for n, _ in ARMS] == ["eager", "eager_repeat", "captured", "padded"]
    for n, v in ARMS:
        assert f"**{n}**" in plan
    assert (
        "`NANOSERVE_GRAPH_PREFILL=padded`" in plan and dict(ARMS)["padded"] == "padded"
    )
    assert f"at most {SMALL_MARGIN_ULPS} units in the last place" in plan
    assert f"every flip against eager is at most {SMALL_MARGIN_ULPS} ulps" in plan
    assert f"16 to 32 that is {SMALL_MARGIN_ULPS * ulp16(16.0):.3f}" in plan
    assert "`python -m bench.gprefill_diag --max-tokens 128` (part `gp_diag`" in plan


def test_the_step_is_the_requests_sample_count_not_its_token_list():
    """The overlapped step samples before the previous token is appended:
    output_tokens lags by one. The record must follow the samples."""
    from bench.gprefill_diag import Recorder, aligned_steps

    rec = Recorder(store=False, ref=None)
    s = rec.wrap(lambda lg, rs: lg.argmax(-1))
    seq = [torch.tensor([[0.0, 1.0, 0.0]]), torch.tensor([[2.0, 0.0, 0.0]]),
           torch.tensor([[0.0, 0.0, 3.0]])]  # fmt: skip
    lagging = _R(0, 0)
    for k, lg in enumerate(seq):
        lagging.output_tokens = [0] * max(0, k - 1)  # 0, 0, 1: one behind
        s(lg, [lagging])
    assert [rec.top[(0, k)][4] for k in range(3)] == [1, 0, 2]
    assert rec.admissions == [1]
    assert aligned_steps(rec, [[1, 0, 2]]) == {"steps": 3, "mismatched": 0}
    assert aligned_steps(rec, [[0, 2, 9]]) == {"steps": 3, "mismatched": 3}


# --- 2026-12-14: the first run ------------------------------------------------

PLAN_BYTES = 15031
PLAN_SHA256 = "f62529e77efbe519586332280eb5db476c31f472c5e31a79417f25f3543b1b50"


def test_the_first_runs_addendum_is_its_files():
    import hashlib
    import json

    from tests.test_gprefill_default import ROOT

    raw = (ROOT / "docs" / "gprefill_default.md").read_bytes()
    assert hashlib.sha256(raw[:PLAN_BYTES]).hexdigest() == PLAN_SHA256
    d = " ".join(raw[PLAN_BYTES:].decode().split())
    assert d.startswith("## 2026-12-14: the diagnostic's first run")
    run = ROOT / "results" / "gprefill_default" / "diag_run1"
    g = json.loads((run / "gp_diag.json").read_text())
    setup = json.loads((run / "setup.result.json").read_text())
    rc = json.loads((run / "gp_diag.result.json").read_text())
    assert setup["sha"].startswith("c81d255") and rc["rc"] == 0
    assert f"{setup['minutes']} minutes of setup and {rc['minutes']} of diagnostic" in d
    cells = g["cells"]
    assert len(cells) == 6
    assert all(c["pairs"]["eager_repeat"]["rows_differ"] == 0 for c in cells)
    assert all(c["pairs"]["captured_vs_padded"]["rows_differ"] == 0 for c in cells)
    assert all(c["same_admissions"] for c in cells)
    assert all(
        c["eager_diff_max"]["captured"] == c["eager_diff_max"]["padded"] for c in cells
    )
    adm = {c["max_batch"]: c["arms"]["captured"]["admissions"] for c in cells}
    assert adm == {1: [1, 1], 8: [8, 2, 2, 2, 2], 32: [32, 8, 8, 8, 8]}
    flips = [
        (c["engine"], c["max_batch"], r)
        for c in cells
        for r in c["pairs"]["captured"]["rows"]
    ]
    pad = [
        (c["engine"], c["max_batch"], r)
        for c in cells
        for r in c["pairs"]["padded"]["rows"]
    ]
    assert [(e, b, r["row"], r["step"]) for e, b, r in flips] == [
        (e, b, r["row"], r["step"]) for e, b, r in pad
    ]
    assert len(flips) == 9 and len({(e, b) for e, b, _ in flips}) == 5
    assert ("paged_fused_graph", 1) not in {(e, b) for e, b, _ in flips}
    assert "9 rows in five cells, none at `paged_fused_graph` max batch 1" in d
    # the recorded eager top token at each flip is the one emitted after it
    for e, b, r in flips:
        cell = next(c for c in cells if c["engine"] == e and c["max_batch"] == b)
        eager = cell["tokens"]["eager"][r["row"]]
        assert r["ref_top"][0] == eager[r["step"] + 1] != eager[r["step"]]
    m = g["verdict"]["flip_margins_ulps"]
    assert f"({min(m):.0f} to {max(m):.0f} ulps)" in d
    assert g["verdict"]["reading"] == "large-margin flip" and '"large-margin flip"' in d


# --- 2026-12-14: the second run -----------------------------------------------

RUN1_BYTES = 16876
RUN1_SHA256 = "379f1dc95be34d4a4efa8a7a5a1a3a2f91c0cc75b32a30de6b6ae788962fc1fd"


def test_the_second_runs_addendum_is_its_files():
    import hashlib
    import json

    from bench.gprefill_diag import SMALL_MARGIN_ULPS, verdict
    from tests.test_gprefill_default import ROOT

    raw = (ROOT / "docs" / "gprefill_default.md").read_bytes()
    assert hashlib.sha256(raw[:RUN1_BYTES]).hexdigest() == RUN1_SHA256
    d = " ".join(raw[RUN1_BYTES:].decode().split())
    assert d.startswith("## 2026-12-14: the diagnostic's second run: reading 4")
    run = ROOT / "results" / "gprefill_default" / "diag_run2"
    g = json.loads((run / "gp_diag.json").read_text())
    setup = json.loads((run / "setup.result.json").read_text())
    rc = json.loads((run / "gp_diag.result.json").read_text())
    assert setup["sha"].startswith("3891fd8") and not setup["dirty"] and rc["rc"] == 0
    assert f"{setup['minutes']} minutes of setup and {rc['minutes']} of diagnostic" in d
    cells = g["cells"]
    # the verdict recomputes from the cells, and it is reading 4
    assert verdict(cells) == g["verdict"]
    assert g["verdict"]["reading"] == "capture exact; flips are padding's rounding"
    assert all(
        a["aligned"]["mismatched"] == 0 for c in cells for a in c["arms"].values()
    )
    assert all(a["aligned"]["steps"] > 0 for c in cells for a in c["arms"].values())
    assert all(
        c["eager_diff_max"]["captured"] == c["eager_diff_max"]["padded"] for c in cells
    )
    flips = [r for c in cells for r in c["pairs"]["captured"]["rows"]]
    pad = [r for c in cells for r in c["pairs"]["padded"]["rows"]]
    assert [(r["row"], r["step"]) for r in flips] == [
        (r["row"], r["step"]) for r in pad
    ]
    m = [r["ref_margin_ulps"] for r in flips]
    assert len(flips) == 9 and max(m) <= SMALL_MARGIN_ULPS
    assert f"is {min(m):.0f} to {max(m):.0f} fp16 ulps" in d
    ties = sum(r["ref_margin"] == 0 for r in flips)
    assert f"(0 at {ties} of the 9: an exact tie in fp16)" in d
    near = max(max(r["eager_diff_max_before"], r["eager_diff_at"]) for r in flips)
    assert f"at most {near:g} from eager's" in d
    # every flip's recorded top two are the two tokens the builds chose
    for c in cells:
        for r in c["pairs"]["captured"]["rows"]:
            assert r["ref_top"][4] == r["ref_token"]
            assert {r["ref_token"], r["token"]} == {r["ref_top"][0], r["ref_top"][2]}
    big = [
        c["eager_diff_max"]["captured"]
        for c in cells
        if c["pairs"]["captured"]["rows_differ"]
    ]
    assert f"reaches {int(min(big))} to {int(max(big))} in the cells" in d
    b1 = next(
        c
        for c in cells
        if c["engine"] == "paged_fused_graph_compiled" and c["max_batch"] == 1
    )
    (r,) = b1["pairs"]["captured"]["rows"]
    assert f"an {b1['prompt_tokens'][r['row']]}-token prompt padded to 24" in d
