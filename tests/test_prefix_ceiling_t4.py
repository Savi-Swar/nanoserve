"""The T4 prefix-attention profile (docs/prefix_ceiling_t4.md): its scorer
on synthetic outputs, the Kaggle wrapper, the doc's bands against the
scorer's, and the committed figures the doc quotes."""

from __future__ import annotations

import copy
import importlib.util
import json
import pathlib

import pytest

from bench import prefix_ceiling_summary as s

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/prefix_ceiling_t4.md"
SHA = "d" * 40


def _m(x, spread=0.02):
    return {"mean": x, "min": x - spread, "max": x + spread}


def _session(k80=1.8, ku=6.0, ks=4.8, s80=21.0, s396=25.0, spread=0.02):
    def row(ctx, shared, x):
        return {
            "ctx": ctx,
            "B": 32,
            "shared": shared,
            "ms_per_step": {s.SERVED: _m(x, spread), "unfused_s1": _m(x + 9)},
        }

    def prof(ctx, x):
        return {
            "B": 32,
            "ctx_tokens": ctx,
            "step_ms_mean": x,
            "step_ms_min": x - spread,
            "step_ms_max": x + spread,
        }

    decoy = {"ctx": 396, "B": 8, "shared": 320, "ms_per_step": {s.SERVED: _m(0.1)}}
    return {
        "setup.result": {
            "sha": SHA,
            "dirty": "",
            "rc_checkout": 0,
            "rc_sync": 0,
            "rc_vllm": 0,
            "nvidia_smi": "Tesla T4, 15360 MiB, 580.1, 1590 MHz, 70.00 W",
        },
        "cuda.result": {"rc": 0},
        "attn_sweep.result": {"rc": 0},
        "stepprof_f1.result": {"rc": 0},
        "attn_sweep": {
            "rows": [decoy, row(80, 0, k80), row(396, 0, ku), row(396, 320, ks)]
        },
        "stepprof_f1": {
            "results": [
                {**prof(396, 9.0), "B": 8},
                prof(80, s80),
                prof(396, s396),
            ]
        },
    }


def test_a_clean_session_in_every_band_is_a_go():
    out = s.score(_session(), SHA)
    assert out["items"] == {"1": True, "2": True, "3": True, "4": True}
    assert out["verdict"] == "go" and out["items_held"] == 4
    assert out["kernel_ceiling"]["ms"] == pytest.approx(3.0)
    assert out["kernel_ceiling"]["ctx396_shared_ms"] == 4.8
    assert out["step_delta"]["ms"] == pytest.approx(4.0)
    assert out["sharing"]["saves_share"] == pytest.approx(0.2)
    assert out["needed_ms"] == 0.94 and out["go_ms"] == 1.20


@pytest.mark.parametrize(
    "ks, held",
    [(5.99, True), (6.01, False), (3.31, True), (3.29, False)],
)
def test_item_2_sharing_band_edges(ks, held):
    # unshared 6.0: sharing saves (6.0 - ks) / 6.0, band 0 to 0.45
    assert s.score(_session(ks=ks), SHA)["items"]["2"] is held


@pytest.mark.parametrize(
    "ks, held",
    [(3.01, True), (2.99, False), (6.39, True), (6.41, False)],
)
def test_item_3_ceiling_band_edges(ks, held):
    # ctx 80 at 1.8: the ceiling is ks - 1.8, band 1.2 to 4.6
    out = s.score(_session(ks=ks, ku=8.0), SHA)
    assert out["items"]["3"] is held


@pytest.mark.parametrize(
    "s396, held",
    [(23.51, True), (23.49, False), (27.49, True), (27.51, False)],
)
def test_item_4_step_band_edges(s396, held):
    assert s.score(_session(s396=s396), SHA)["items"]["4"] is held


def test_items_3_and_4_need_ranges_apart():
    d = _session(spread=0.02)
    d["attn_sweep"]["rows"][1]["ms_per_step"][s.SERVED]["max"] = 4.78  # = ks min
    out = s.score(d, SHA)
    assert out["items"]["3"] is False and out["verdict"] == "no_go"
    d = _session()
    d["stepprof_f1"]["results"][1]["step_ms_max"] = 24.98  # = step 396 min
    out = s.score(d, SHA)
    assert out["items"]["4"] is False and out["verdict"] == "no_go"


@pytest.mark.parametrize(
    "ks, s396, verdict",
    [
        (3.01, 22.21, "go"),  # ceiling 1.21, step 1.21: both just over the line
        (2.99, 25.0, "no_go"),
        (4.8, 22.19, "no_go"),
        (2.2, 21.5, "no_go"),
    ],
)
def test_the_go_rule_needs_both_differences_at_1_20(ks, s396, verdict):
    assert s.score(_session(ks=ks, s396=s396), SHA)["verdict"] == verdict


def test_the_go_rule_reads_the_shared_cell_at_batch_32():
    d = _session()
    # the unshared 396 cell and the batch-8 cell would both read as a no-go
    d["attn_sweep"]["rows"][2]["ms_per_step"][s.SERVED] = _m(2.0)
    assert s.score(d, SHA)["verdict"] == "go"
    d["attn_sweep"]["rows"][3]["ms_per_step"][s.SERVED] = _m(2.0)
    assert s.score(d, SHA)["verdict"] == "no_go"


CHANGES = {
    "another commit": lambda d: d["setup.result"].update(sha="e" * 40),
    "a short sha": lambda d: d["setup.result"].update(sha="d" * 12),
    "a dirty tree": lambda d: d["setup.result"].update(dirty=" M bench/x.py"),
    "checkout failed": lambda d: d["setup.result"].update(rc_checkout=1),
    "sync failed": lambda d: d["setup.result"].update(rc_sync=1),
    "not a T4": lambda d: d["setup.result"].update(nvidia_smi="NVIDIA L4, 23034 MiB"),
    "cuda tests failed": lambda d: d["cuda.result"].update(rc=1),
    "sweep failed": lambda d: d["attn_sweep.result"].update(rc=124),
    "profile failed": lambda d: d["stepprof_f1.result"].update(rc=1),
    "no profile result": lambda d: d.update({"stepprof_f1.result": None}),
    "no sweep": lambda d: d.update(attn_sweep=None),
    "no shared cell": lambda d: d["attn_sweep"]["rows"].pop(3),
    "no ctx-80 cell": lambda d: d["attn_sweep"]["rows"].pop(1),
    "no unshared cell": lambda d: d["attn_sweep"]["rows"].pop(2),
    "no served kernel": lambda d: d["attn_sweep"]["rows"][3]["ms_per_step"].pop(
        s.SERVED
    ),
    "no ctx-396 step": lambda d: d["stepprof_f1"]["results"].pop(2),
    "no ctx-80 step": lambda d: d["stepprof_f1"]["results"].pop(1),
}


@pytest.mark.parametrize("change", sorted(CHANGES))
def test_an_incomplete_session_is_void(change):
    d = copy.deepcopy(_session())
    CHANGES[change](d)
    out = s.score(d, SHA)
    assert out["items"]["1"] is False and out["verdict"] == "void"
    assert out["items_held"] <= 3


def test_without_the_pinned_commit_the_session_is_void():
    assert s.score(_session())["verdict"] == "void"
    assert s.score(_session(), "e" * 40)["verdict"] == "void"


def test_load_dir_and_main_read_the_part_files(tmp_path, capsys):
    d = _session()
    for name, obj in d.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(obj))
    assert s.load_dir(str(tmp_path)) == d
    out = tmp_path / "summary.json"
    assert s.main([str(tmp_path), "--pinned", SHA, "--out", str(out)]) == 0
    assert json.loads(out.read_text())["verdict"] == "go"
    assert json.loads(capsys.readouterr().out)["pinned"] == SHA
    (tmp_path / "attn_sweep.json").write_text("{not json")
    assert s.load_dir(str(tmp_path))["attn_sweep"] is None
    with pytest.raises(SystemExit):
        s.main([str(tmp_path)])


def _wrapper():
    spec = importlib.util.spec_from_file_location(
        "kaggle_prefix_ceiling_t4", ROOT / "scripts/kaggle_prefix_ceiling_t4.py"
    )
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    return w


def test_the_wrapper_runs_the_predicted_parts(monkeypatch):
    monkeypatch.setenv("NANOSERVE_FUSED_ATTN", "3")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", "/x")
    monkeypatch.setenv("VIRTUAL_ENV", "/y")
    w = _wrapper()
    assert w.PARTS == "setup,cuda,attn_sweep,stepprof"
    assert w.ENV == {
        "NANOSERVE_PARTS": w.PARTS,
        "NANOSERVE_OUT": "/kaggle/working/out",
        "NANOSERVE_REPO": "/tmp/nanoserve-repro",
        "NANOSERVE_CUDA_TESTS": "tests/test_fused_rope_attention.py",
        "NANOSERVE_STEPPROF_FLAGS": "1",
    }
    assert w.SESSION_S == 5400
    env = w.run_env(SHA)
    assert env["NANOSERVE_SHA"] == SHA and env["NANOSERVE_PARTS"] == w.PARTS
    assert "NANOSERVE_FUSED_ATTN" not in env and "VIRTUAL_ENV" not in env
    assert not [k for k in env if k.startswith("UV_")]
    assert "PATH" in env
    monkeypatch.setattr(w, "SHA", "__SHA__")
    with pytest.raises(SystemExit, match="40-hex"):
        w.main()


def test_repro_runs_those_parts_as_the_scorer_reads_them():
    src = (ROOT / "scripts/repro_t4.py").read_text()
    # the cells the scorer reads: the 1.5B shape, contexts 80 and 396,
    # batch 32, the 320-token shared prefix, and the flag in the file name
    assert 'PROFILE_CTX = "80 396"' in src
    assert 'PROFILE = f"--batches 8 32 --ctx {PROFILE_CTX}"' in src
    assert '"NANOSERVE_ATTN_SHAPE", "1.5b"' in src
    assert "--shared 0 320 --batches 8 32 --splits 1 2 4" in src
    assert 'name = f"stepprof_f{flag}"' in src
    assert (s.B, s.CTX_SHORT, s.CTX_LONG, s.SHARED) == (32, 80, 396, 320)
    from bench import fused_attn_bench as fab

    assert "fused" in fab.micro_kinds([4]) and s.SERVED == "fused_s1"


def test_the_doc_states_the_scorers_bands_and_rule():
    doc = " ".join(DOC.read_text().split())
    assert "takes 0% to 45% off" in doc and s.SHARING_BAND == (0.0, 0.45)
    assert "is 1.2 to 4.6 ms a step, ranges apart" in doc
    assert s.CEILING_BAND == (1.2, 4.6)
    assert "is 2.5 to 6.5 ms, ranges apart" in doc and s.STEP_BAND == (2.5, 6.5)
    assert "each at least 1.20 ms with ranges apart" in doc and s.GO_MS == 1.20
    assert "0.94 ms the target needs, plus 0.26 ms" in doc
    assert s.GO_MS - s.NEEDED_MS == pytest.approx(0.26)
    assert "`setup,cuda,attn_sweep,stepprof`" in doc
    assert _wrapper().PARTS == "setup,cuda,attn_sweep,stepprof"


def _cell(doc, name, c=32):
    (cell,) = [
        x
        for x in doc["cells"]
        if x["concurrency"] == c and x["server"].startswith(name)
    ]
    return cell["runs"]


def test_the_committed_figures_the_doc_quotes():
    doc = " ".join(DOC.read_text().split())
    need, tpot = [], []
    for order, ns, v in (
        ("vllm_first", "1221.4", "1100.7"),
        ("nanoserve_first", "1217.9", "1098.4"),
    ):
        d = json.loads(
            (ROOT / f"results/repro_t4_fused/headline_fused_{order}.json").read_text()
        )
        a, b = _cell(d, "nanoserve"), _cell(d, "vllm")
        assert {r["completion_tokens"] for r in a + b} == {8192}
        ma = sum(r["tokens_per_s"] for r in a) / 3
        mb = sum(r["tokens_per_s"] for r in b) / 3
        assert f"{ma:.1f}" == ns and f"{mb:.1f}" == v and ns in doc and v in doc
        # 64 requests a run, 127 steps each after the first token
        need.append((8192 / ma - 8192 / (1.15 * mb)) / (64 * 127) * 1e3 * 32)
        tpot += [r["tpot_p50_ms"] for r in a]
    assert [f"{x:.2f}" for x in need] == ["0.93", "0.95"]
    assert f"{sum(need) / 2:.2f}" == "0.94" == f"{s.NEEDED_MS:.2f}"
    assert "about 0.94 ms (0.93 and 0.95 by order)" in doc
    assert "8,192 tokens: 64 requests in two waves of 32" in doc
    assert (f"{min(tpot):.1f}", f"{max(tpot):.1f}") == ("24.3", "24.4")
    assert "24.3 to 24.4 ms" in doc
    short = []
    for order in ("vllm_first", "nanoserve_first"):
        d = json.loads(
            (ROOT / f"results/fused_default/session/short_fd_{order}.json").read_text()
        )
        (cell,) = [
            x
            for x in d["cells"]
            if x["concurrency"] == 32 and x["server"].endswith("+skip_idle")
        ]
        short += [r["tpot_p50_ms"] for r in cell["runs"]]
    assert (f"{min(short):.1f}", f"{max(short):.1f}") == ("21.7", "21.8")
    assert "21.7 to 21.8 ms" in doc

    def micro(name, ctx, B):
        d = json.loads((ROOT / f"results/{name}.json").read_text())
        (row,) = [r for r in d["rows"] if (r["ctx"], r["B"]) == (ctx, B)]
        return f"{row['ms_per_step']['fused_s1']['mean']:.2f}"

    assert micro("fused_attn_micro_t4_short", 128, 8) == "1.07"
    assert micro("fused_attn_micro_t4_longctx", 512, 8) == "2.51"
    assert micro("fused_attn_micro_t4_short", 128, 32) == "2.43"
    assert "1.07 ms a step at batch 8 and 128 tokens, 2.51 ms at batch 8" in doc
    assert "2.43 ms at batch 32 and 128" in doc
    gap = " ".join((ROOT / "docs/l4_7b_gap.md").read_text().split())
    assert "| 23.9% | hit |" in gap and "saw 23.9%" in doc
