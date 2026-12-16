"""The second prediction for the captured-prefill default
(docs/gprefill_default_2.md): the new gate's rules, its exit code, the
part and wrapper, the scorer (one failing case per rule), and the doc's
ties to both."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REF = "abc123def456"

# --- the gate -----------------------------------------------------------------


def _gcell(**broken):
    """One diagnostic cell that passes the new gate, with one rule broken by
    name."""
    want = [4, 3]
    toks = {
        n: [[1] * 4, [2] * 3] for n in ("eager", "eager_repeat", "captured", "padded")
    }
    arms = {
        "eager": {"graph_prefill": False, "capture": None, "replays": 0},
        "eager_repeat": {"graph_prefill": False, "capture": None, "replays": 0},
        "captured": {"graph_prefill": True, "capture": True, "replays": 2},
        "padded": {"graph_prefill": True, "capture": False, "replays": 2},
    }
    for a in arms.values():
        a["aligned"] = {"steps": 7, "mismatched": 0}
    pairs = {
        k: {"rows_differ": 0, "rows": []}
        for k in ("eager_repeat", "captured", "padded", "captured_vs_padded")
    }
    c = {"engine": "paged_fused_graph", "max_batch": 1, "tokens_per_request": want,
         "tokens": toks, "arms": arms, "pairs": pairs, "same_admissions": True}  # fmt: skip
    for k in broken:
        if k == "captured_vs_padded":
            pairs[k]["rows_differ"] = 1
        elif k == "admissions":
            c["same_admissions"] = False
        elif k == "eager_repeat":
            pairs[k]["rows_differ"] = 1
        elif k == "short_row":
            toks["padded"][1] = [2, 2]
        elif k == "misaligned":
            arms["captured"]["aligned"]["mismatched"] = 1
        elif k == "steps":
            arms["eager"]["aligned"]["steps"] = 6
        elif k == "eager_built":
            arms["eager"]["graph_prefill"] = True
        elif k == "padded_captured":
            arms["padded"]["capture"] = True
        elif k == "captured_not_captured":
            arms["captured"]["capture"] = False
        elif k == "no_replay":
            arms["padded"]["replays"] = 0
        else:
            raise KeyError(k)
    return c


def test_a_clean_cell_passes_and_flips_against_eager_do_not_fail_it():
    from bench.gprefill_diag import gate_cell

    c = _gcell()
    c["pairs"]["captured"] = {"rows_differ": 1, "rows": [{"row": 0, "step": 2}]}
    assert gate_cell(c)["pass"] is True


@pytest.mark.parametrize(
    "rule",
    ["captured_vs_padded", "admissions", "eager_repeat", "short_row", "misaligned",
     "steps", "eager_built", "padded_captured", "captured_not_captured", "no_replay"],
)  # fmt: skip
def test_each_rule_fails_the_cell(rule):
    from bench.gprefill_diag import gate_cell

    assert gate_cell(_gcell(**{rule: True}))["pass"] is False


def test_the_gate_needs_six_passing_cells_and_the_variable_unset():
    from bench.gprefill_diag import GATE_CELLS, gate

    six = [_gcell() for _ in range(GATE_CELLS)]
    assert GATE_CELLS == 6
    assert gate(six, True)["all_pass"] is True
    assert gate(six, False)["all_pass"] is False
    assert gate(six[:5], True)["all_pass"] is False
    assert gate(six[:5] + [_gcell(captured_vs_padded=True)], True)["all_pass"] is False
    c = _gcell()
    c["pairs"]["captured"] = {
        "rows_differ": 1,
        "rows": [
            {"row": 1, "step": 2, "ref_margin_ulps": 1.0, "eager_diff_max_before": 0.03}
        ],
    }
    g = gate(six[:5] + [c], True)
    assert g["all_pass"] is True
    assert g["flips_vs_eager"] == [
        {"engine": "paged_fused_graph", "max_batch": 1, "row": 1, "step": 2,
         "ref_margin_ulps": 1.0, "eager_diff_max_before": 0.03}
    ]  # fmt: skip


@pytest.mark.parametrize(("passes", "flag", "rc"), [(True, True, 0), (False, True, 1),
                                                     (False, False, 0)])  # fmt: skip
def test_the_gate_flag_sets_the_exit_code(monkeypatch, tmp_path, passes, flag, rc):
    from bench import gprefill_diag as d

    monkeypatch.setattr(
        d,
        "diag",
        lambda m, t: {"cells": [], "verdict": {}, "gate": {"all_pass": passes}},
    )
    out = tmp_path / "g.json"
    args = ["--out", str(out)] + (["--gate"] if flag else [])
    assert d.main(args) == rc
    assert json.loads(out.read_text())["gate"]["all_pass"] is passes


def test_lora_never_builds_the_bucketed_prefill():
    src = (ROOT / "server" / "paged_exec.py").read_text()
    assert "if gp_mode is not None and self.lora is None:" in src


# --- the part and the wrapper -------------------------------------------------


def test_the_part_runs_the_new_gate(tmp_path):
    from tests.test_gprefill_default import _repro

    res = _repro("gp_gate2,short_gp", tmp_path)
    ((name, cmd),) = res["profiles"]
    assert name == "gp_gate2"
    assert "-m bench.gprefill_diag --gate " in cmd and "--max-tokens 128" in cmd
    assert cmd.endswith("/gp_gate2.json")
    assert [c[0] for c in res["compares"]] == [
        "short_gp_vllm_first",
        "short_gp_nanoserve_first",
    ]


def test_the_wrapper_runs_the_new_gate_then_the_session():
    from tests.test_gprefill_default import _wrapper

    w = _wrapper()
    assert w.GATE == "gp_gate2" and w.PARTS == "gp_gate2,short_gp"


# --- the scorer ---------------------------------------------------------------

BASE = {
    "vllm": (26.5, 68.2, 14.5),
    "default": (26.0, 66.6, 14.85),
    "eager": (39.5, 66.2, 14.86),
}
SCALE = {1: 1, 8: 7.4, 32: 21}


def _session(tmp_path, over=None, *, gate=None, gate_rc=0, setup=None, env=None,
             info=None, errors=0, git=None):  # fmt: skip
    """A session directory. over(c, order, arm) returns overrides for
    (ttft, tokens/s, tpot, spread) of that arm's cell."""
    from bench import gprefill_default2_summary as s2
    from bench.gprefill_diag import GATE_CELLS

    d = tmp_path / "s"
    d.mkdir(parents=True)
    su = {
        "sha": REF + "7890",
        "dirty": "",
        "rc_checkout": 0,
        "rc_sync": 0,
        "rc_vllm": 0,
    }
    (d / "setup.result.json").write_text(json.dumps(su | (setup or {})))
    g = gate or {
        "variable_unset": True,
        "all_pass": True,
        "cells": [{"pass": True}] * GATE_CELLS,
        "flips_vs_eager": [{"ref_margin_ulps": 1.0}, {"ref_margin_ulps": 0.0}],
    }
    (d / "gp_gate2.json").write_text(json.dumps({"gate": g}))
    (d / "gp_gate2.result.json").write_text(json.dumps({"rc": gate_rc}))
    for o in s2.ORDERS:
        out = []
        for c in s2.CONCURRENCY:
            for n, server in s2.ARMS.items():
                t, s, p = BASE[n]
                spread = 0.001
                if over:
                    t, s, p, spread = over(c, o, n, (t, s, p, spread))
                i = {"fused_attn": "1" if n != "vllm" else None,
                     "graph_prefill": [[1, 24]] if n == "default" else None}  # fmt: skip
                if info:
                    i = i | (info(c, o, n) or {})
                runs = [
                    {
                        "tokens_per_s": s * SCALE[c] * (1 + k * spread),
                        "ttft_p50_ms": t,
                        "tpot_p50_ms": p,
                        "errors": errors if (n, k) == ("eager", 0) else 0,
                        "samples": [
                            {"prompt_id": j, "text_sha": f"t{j}"} for j in range(8)
                        ],
                    }  # fmt: skip
                    for k in range(3)
                ]
                out.append(
                    {"server": server, "concurrency": c, "runs": runs, "server_info": i}
                )
        e = {"git": (git or {}).get(o, REF[:7]), "git_dirty": False, "vllm": "0.34.0",
             "gpu": "Tesla T4", "nanoserve_env": (env or {}).get(o, {})}  # fmt: skip
        (d / f"short_gp_{o}.json").write_text(
            json.dumps({"cells": out, "environment": e, "complete": True})
        )
        (d / f"short_gp_{o}.result.json").write_text(json.dumps({"rc": 0}))
    return d


def _score(d, ref=REF, base=None):
    from bench import gprefill_default2_summary as s2

    return s2.summarize(str(d), ref, vllm_1214_path=base)


def _baseline(tmp_path, ratio=1.0):
    cells = {
        str(c): {o: {"vllm": {"mean": BASE["vllm"][1] * SCALE[c] * 1.001 / ratio}}
                 for o in ("vllm_first", "nanoserve_first")}
        for c in (1, 8, 32)
    }  # fmt: skip
    p = tmp_path / "base.json"
    p.write_text(json.dumps({"session": {"cells": cells}}))
    return str(p)


def test_a_session_that_hits_every_item(tmp_path):
    s = _score(_session(tmp_path), base=_baseline(tmp_path))
    assert {k: v["hit"] for k, v in s["items"].items()} == {
        str(i): True for i in range(1, 11)
    }
    assert s["decision"] == {"default": "stays", "why": None}
    assert s["reported"]["1"][0]["same"] == 8


def test_item_10_needs_its_baseline(tmp_path):
    d = _session(tmp_path)
    assert _score(d)["items"]["10"] == {"got": None, "hit": False}
    assert not _score(d, base=_baseline(tmp_path, ratio=1.05))["items"]["10"]["hit"]


def _only(c0, o0, n0, fn):
    def over(c, o, n, v):
        return fn(v) if (c, o, n) == (c0, o0, n0) else v

    return over


def test_a_band_met_in_one_order_only_is_missed(tmp_path):
    # default's first token 2 ms later in one order: delta -11.5 there, inside
    # item 3's band; 25 ms later: -0.5, outside it, in that order only
    d = _session(
        tmp_path, _only(1, "nanoserve_first", "default", lambda v: (v[0] + 13, *v[1:]))
    )
    s = _score(d)
    assert s["items"]["3"]["got"]["1"] == [pytest.approx(-13.5), pytest.approx(-0.5)]
    assert not s["items"]["3"]["hit"]


def test_item_5_reads_concurrency_8(tmp_path):
    d = _session(
        tmp_path, _only(8, "vllm_first", "default", lambda v: (v[0] + 12, *v[1:]))
    )
    s = _score(d)
    assert s["items"]["3"]["hit"] and not s["items"]["5"]["hit"]


def test_a_later_first_token_in_one_order_keeps_the_default(tmp_path):
    later = lambda v: (45.0, *v[1:])  # noqa: E731
    one = _score(_session(tmp_path / "a", _only(1, "vllm_first", "default", later)))
    assert one["decision"]["default"] == "stays"

    def both(c, o, n, v):
        return later(v) if (c, n) == (1, "default") else v

    two = _score(_session(tmp_path / "b", both))
    assert two["decision"] == {
        "default": "off",
        "why": "slower first token at concurrency 1",
    }


def test_slower_tokens_per_s_turns_it_off_only_when_apart_in_each_order(tmp_path):
    def slow(spread):
        def over(c, o, n, v):
            if (c, n) == (8, "default"):
                return (v[0], v[1] * 0.97, v[2], spread)
            return v

        return over

    apart = _score(_session(tmp_path / "a", slow(0.001)))
    assert apart["decision"] == {"default": "off", "why": "slower at concurrency 8"}
    overlap = _score(_session(tmp_path / "b", slow(0.05)))
    assert overlap["decision"]["default"] == "stays"

    def slower_overlapping(c, o, n, v):
        # 0.95 x eager with runs +0%, +4%, +8%: lower mean, ranges overlap
        if (c, n) == (8, "default"):
            return (v[0], BASE["eager"][1] * 0.95, v[2], 0.04)
        return v

    s = _score(_session(tmp_path / "d", slower_overlapping))
    for x in s["session"]["cells"]["8"].values():
        assert x["default_over_eager"] < 1 and not x["default_eager_apart"]
    assert s["decision"]["default"] == "stays"

    def one_order(c, o, n, v):
        return slow(0.001)(c, o, n, v) if o == "vllm_first" else v

    assert _score(_session(tmp_path / "c", one_order))["decision"]["default"] == "stays"


def test_item_9_misses_when_the_c1_row_is_met(tmp_path):
    def fast(c, o, n, v):
        return (v[0], 70.0, *v[2:]) if (c, n) == (1, "default") else v

    s = _score(_session(tmp_path, fast))
    assert s["scoreboard"]["c1"]["met"] and not s["items"]["9"]["hit"]


@pytest.mark.parametrize(
    ("flips", "hit"),
    [([], True), ([{"ref_margin_ulps": 8.0}], True), ([{"ref_margin_ulps": 8.5}], False),
     ([{"ref_margin_ulps": None}], False), (None, False)],
)  # fmt: skip
def test_item_8_is_the_gates_flip_margins(tmp_path, flips, hit):
    from bench.gprefill_diag import GATE_CELLS

    g = {
        "variable_unset": True,
        "all_pass": True,
        "cells": [{"pass": True}] * GATE_CELLS,
    }
    if flips is not None:
        g["flips_vs_eager"] = flips
    assert _score(_session(tmp_path, gate=g))["items"]["8"]["hit"] is hit


@pytest.mark.parametrize(
    "gate",
    [{"variable_unset": True, "all_pass": True, "cells": [{"pass": True}] * 5},
     {"variable_unset": False, "all_pass": True, "cells": [{"pass": True}] * 6},
     {"variable_unset": True, "all_pass": False, "cells": [{"pass": True}] * 6},
     {"variable_unset": True, "all_pass": True, "cells": [{"pass": True}] * 5 + [{"pass": False}]}],
)  # fmt: skip
def test_the_gate_item_and_the_decision_need_the_whole_gate(tmp_path, gate):
    s = _score(_session(tmp_path, gate=gate))
    assert not s["items"]["2"]["hit"]
    assert s["decision"] == {"default": "off", "why": "the gate did not pass"}


def test_a_gate_rc_other_than_0_fails_it(tmp_path):
    assert not _score(_session(tmp_path, gate_rc=1))["items"]["2"]["hit"]


@pytest.mark.parametrize(
    "kw",
    [
        {"setup": {"rc_vllm": 1}},
        {"setup": {"dirty": "M x"}},
        {"env": {"vllm_first": {"NANOSERVE_GRAPH_PREFILL": "1"}}},
        {"env": {"nanoserve_first": {"NANOSERVE_FUSED_ATTN": "1"}}},
        {"errors": 1},
        # two commits, both prefixes of the pinned setup sha: only the
        # one-commit rule fails it
        {"git": {"vllm_first": "abc123d", "nanoserve_first": "abc123de"}},
        {
            "info": lambda c, o, n: (
                {"graph_prefill": [[1, 16]]} if n == "eager" else None
            )
        },
        {"info": lambda c, o, n: {"graph_prefill": None} if n == "default" else None},
        {
            "info": lambda c, o, n: (
                {"fused_attn": "0"} if (n, c) == ("eager", 32) else None
            )
        },
    ],
)
def test_each_validity_rule(tmp_path, kw):
    assert _score(_session(tmp_path))["items"]["1"]["hit"]
    assert not _score(_session(tmp_path / "x", **kw))["items"]["1"]["hit"]


def test_validity_needs_the_pinned_commit(tmp_path):
    d = _session(tmp_path)
    assert _score(d)["items"]["1"]["hit"]
    assert not _score(d, ref="0123456789ab")["items"]["1"]["hit"]
    assert not _score(d, ref="")["items"]["1"]["hit"]


# --- the doc -------------------------------------------------------------------


def _doc():
    return " ".join((ROOT / "docs" / "gprefill_default_2.md").read_text().split())


def test_the_doc_quotes_the_scorers_bands_and_rules():
    from bench import gprefill_default2_summary as s2
    from bench.gprefill_diag import GATE_CELLS, SMALL_MARGIN_ULPS
    from tests.test_gprefill_default import _rng

    d = _doc()
    lo, hi = _rng(s2.PRED_TTFT_DELTA_C1_MS)
    assert f"concurrency 1, default minus eager: {lo} to {hi.lstrip('+')} ms" in d
    lo, hi = _rng(s2.PRED_TTFT_DELTA_C8_MS)
    assert f"concurrency 8, default minus eager: {lo} to {hi.lstrip('+')} ms" in d
    assert (
        "default over vLLM: {:.2f} to {:.2f}.".format(*s2.PRED_TTFT_C1_OVER_VLLM) in d
    )
    t = s2.PRED_TPOT_DELTA_MS
    assert (
        "default minus eager: {} to {} ms at concurrency 1, {} to {} ms at 8 and at 32".format(
            *_rng(t[1], "{:.1f}"), *_rng(t[8], "{:.1f}")
        )
        in d
    )
    e = s2.PRED_DEFAULT_OVER_EAGER
    assert (
        "default over eager: {:.3f} to {:.3f} at concurrency 1, {:.3f} to {:.3f} at 8, "
        "{:.3f} to {:.3f} at 32".format(*e[1], *e[8], *e[32])
    ) in d
    assert "within 4% of its mean in the 2026-12-14 session" in d
    assert f"at most {SMALL_MARGIN_ULPS} fp16 ulps of its top logit" in d
    assert GATE_CELLS == 6 and "all six cells, rc 0" in d
    assert (
        "`python -m bench.gprefill_diag --gate --max-tokens 128` (part `gp_gate2`)" in d
    )
    assert "parts `gp_gate2,short_gp`" in d
    assert "neither `NANOSERVE_GRAPH_PREFILL` nor `NANOSERVE_FUSED_ATTN`" in d
    assert set(s2.VARS) == {"NANOSERVE_GRAPH_PREFILL", "NANOSERVE_FUSED_ATTN"}


def test_the_doc_quotes_the_failed_gate_and_the_diagnostic():
    d = _doc()
    gate = json.loads(
        (ROOT / "results/gprefill_default/premerge_gate/gp_gate.json").read_text()
    )
    exact = sum(c["pass"] for c in gate["cells"])
    assert f"{exact} of {len(gate['cells'])} cells exact" in d
    run2 = json.loads(
        (ROOT / "results/gprefill_default/diag_run2/gp_diag.json").read_text()
    )
    v = run2["verdict"]
    assert v["reading"] == "capture exact; flips are padding's rounding"
    m = v["flip_margins_ulps"]
    assert f"{v['flips_vs_eager']} rows in five cells" in d
    assert f"margin {min(m):.0f} to {max(m):.0f} units in the last place" in d
    assert f"{sum(x == 0 for x in m)} of them exact ties" in d
    assert "one 18-token prompt padded to 24 took the other token at step 72" in d
    b1 = next(
        c for c in run2["cells"]
        if (c["engine"], c["max_batch"]) == ("paged_fused_graph_compiled", 1)
    )  # fmt: skip
    (r,) = b1["pairs"]["captured"]["rows"]
    assert (b1["prompt_tokens"][r["row"]], r["step"]) == (18, 72)


def _run2_numbers():
    from bench.gprefill_diag import SMALL_MARGIN_ULPS

    g = json.loads(
        (ROOT / "results/gprefill_default/diag_run2/gp_diag.json").read_text()
    )
    m = g["verdict"]["flip_margins_ulps"]
    rows = sum(c["requests"] for c in g["cells"])
    assert all(c["pairs"]["captured_vs_padded"]["rows_differ"] == 0 for c in g["cells"])
    return (
        f"{len(m)} of {rows} rows took another token than the unpadded eager path",
        f"0 to {max(m):.0f} units in the last place",
        f"({sum(x == 0 for x in m)} of them exact ties",
        f"{SMALL_MARGIN_ULPS}-ulp threshold stated before the run",
    )


def test_the_readme_says_the_default_is_not_token_identical():
    r = " ".join((ROOT / "README.md").read_text().split())
    assert (
        "**The captured prefill is not token-identical to the eager path**, at any concurrency, max batch 1 included."
        in r
    )
    for s in _run2_numbers():
        assert s in r
    assert (
        "deterministic and token-exact against the same padded forward run eagerly" in r
    )
    assert "it is not a claim of identical output to the old path" in r
    assert "[docs/gprefill_default_2.md](docs/gprefill_default_2.md)" in r
    assert "[diagnostic](results/gprefill_default/diag_run2/gp_diag.json)" in r


def test_the_doc_gives_the_same_figures_and_the_readme_rule():
    d = _doc()
    for s in _run2_numbers():
        assert s in d
    assert "So it holds at every concurrency." in d
    assert (
        "deterministic, and token-exact against the same padded forward run eagerly in all six cells"
        in d
    )
    assert "it is not a claim of identical output to the old path" in d
    assert (
        "Item 8 replaces its item 8" in d
        and "(../results/gprefill_default/diag_run2/)" in d
    )


def test_the_old_prediction_is_left_as_it_was():
    raw = (ROOT / "docs" / "gprefill_default.md").read_bytes()
    pushed = subprocess.run(
        ["git", "show", "88b21d34424f99a9db8047eb4f8fe6d59e128cbf:docs/gprefill_default.md"],
        cwd=ROOT, capture_output=True,
    ).stdout  # fmt: skip
    assert pushed and raw == pushed


def test_scorer_runs_from_the_command_line(tmp_path):
    d = _session(tmp_path)
    out = tmp_path / "o.json"
    got = subprocess.run(
        [sys.executable, "-m", "bench.gprefill_default2_summary", str(d), "--ref", REF,
         "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True,
    )  # fmt: skip
    assert got.returncode == 0, got.stderr
    assert json.loads(out.read_text())["decision"]["default"] == "stays"


# --- 2026-12-14: the pre-merge gate --------------------------------------------

PREDICTION_BYTES = 8890
PREDICTION_SHA256 = "63875d07f27d27dc4f35952b89158949dd6e3b3329a4daa9a715a2530989aec6"


def test_the_prediction_as_pushed_is_a_byte_prefix():
    import hashlib

    raw = (ROOT / "docs" / "gprefill_default_2.md").read_bytes()
    assert hashlib.sha256(raw[:PREDICTION_BYTES]).hexdigest() == PREDICTION_SHA256
    pushed = subprocess.run(
        ["git", "show", "202dae476ca67cdcc2706e80adcff5fe9b638211:docs/gprefill_default_2.md"],
        cwd=ROOT, capture_output=True,
    ).stdout  # fmt: skip
    assert pushed == raw[:PREDICTION_BYTES]
    assert raw[PREDICTION_BYTES:].startswith(
        b"\n## 2026-12-14: the gate passed on this pull request's head\n"
    )


def test_the_gate_addendum_is_the_gate_files():
    run = ROOT / "results" / "gprefill_default" / "premerge_gate2"
    g = json.loads((run / "gp_gate2.json").read_text())
    setup = json.loads((run / "setup.result.json").read_text())
    rc = json.loads((run / "gp_gate2.result.json").read_text())
    assert setup["sha"].startswith("202dae4") and not setup["dirty"]
    assert rc["rc"] == 0 and "--gate" in rc["cmd"]
    assert g["gate"]["all_pass"] is True and g["gate"]["variable_unset"] is True
    assert len(g["gate"]["cells"]) == 6 and all(c["pass"] for c in g["gate"]["cells"])
    d = " ".join(
        (ROOT / "docs" / "gprefill_default_2.md")
        .read_bytes()[PREDICTION_BYTES:]
        .decode()
        .split()
    )
    assert f"{setup['minutes']} minutes of setup and {rc['minutes']} of gate, rc 0" in d
    assert "All six cells passed every check" in d
    run2 = json.loads(
        (ROOT / "results/gprefill_default/diag_run2/gp_diag.json").read_text()
    )
    flips = [
        (f["engine"], f["max_batch"], f["row"], f["step"])
        for f in g["gate"]["flips_vs_eager"]
    ]
    old = [(c["engine"], c["max_batch"], r["row"], r["step"]) for c in run2["cells"]
           for r in c["pairs"]["captured"]["rows"]]  # fmt: skip
    assert flips == old and len(flips) == 9
    m = [f["ref_margin_ulps"] for f in g["gate"]["flips_vs_eager"]]
    assert "the same 9 rows as in the diagnostic's second run" in d
    assert f"at 0 to {max(m):.0f} ulps of eager's top logit" in d and min(m) == 0


# --- the verifier's read of 6fe3959: item 1's remaining rules ------------------


def _compare_file(d, order, fn):
    p = d / f"short_gp_{order}.json"
    x = json.loads(p.read_text())
    fn(x)
    p.write_text(json.dumps(x))


@pytest.mark.parametrize(
    "breakage",
    ["incomplete", "compare_rc", "vllm_version", "not_t4", "dirty_compare", "two_runs"],
)
def test_item_1_rules_on_the_compare_files(tmp_path, breakage):
    d = _session(tmp_path)
    assert _score(d)["items"]["1"]["hit"]
    o = "nanoserve_first"
    if breakage == "incomplete":
        _compare_file(d, o, lambda x: x.update(complete=False))
    elif breakage == "compare_rc":
        (d / f"short_gp_{o}.result.json").write_text(json.dumps({"rc": 1}))
    elif breakage == "vllm_version":
        _compare_file(d, o, lambda x: x["environment"].update(vllm="0.33.0"))
    elif breakage == "not_t4":
        _compare_file(d, o, lambda x: x["environment"].update(gpu="NVIDIA L4"))
    elif breakage == "dirty_compare":
        _compare_file(d, o, lambda x: x["environment"].update(git_dirty=True))
    else:

        def drop(x):
            for c in x["cells"]:
                c["runs"] = c["runs"][:2]

        _compare_file(d, o, drop)
    assert not _score(d)["items"]["1"]["hit"]


def test_the_gate_and_the_diagnostic_build_captured_as_the_default():
    from bench.gprefill_diag import ARMS

    assert dict(ARMS) == {"eager": "0", "eager_repeat": "0", "captured": None,
                          "padded": "padded"}  # fmt: skip


# --- 2026-12-14: two corrections ------------------------------------------------

GATE_ADDENDUM_BYTES = 9664
GATE_ADDENDUM_SHA256 = (
    "6ea56a515261b4ab37d7edbcd1f4940d925ae93599d0b82ea2ea294e33b8c468"
)


def test_the_corrections_follow_the_gate_addendum_and_hold():
    import hashlib

    raw = (ROOT / "docs" / "gprefill_default_2.md").read_bytes()
    assert hashlib.sha256(raw[:GATE_ADDENDUM_BYTES]).hexdigest() == GATE_ADDENDUM_SHA256
    d = " ".join(raw[GATE_ADDENDUM_BYTES:].decode().split())
    assert d.startswith("## 2026-12-14: two corrections")
    # spec_graph builds a graphed state with no default: opt-in
    spec = (ROOT / "server" / "spec_graph.py").read_text()
    assert "graphs=True" in spec and "graph_prefill_default" not in spec
    assert "unset or `0` it does not capture, `=1` it does" in d
    # what run 2 compared between captured and padded
    g = json.loads(
        (ROOT / "results/gprefill_default/diag_run2/gp_diag.json").read_text()
    )
    cells = g["cells"]
    assert all(
        c["eager_diff_max"]["captured"] == c["eager_diff_max"]["padded"] for c in cells
    )
    pairs = [
        (a, b)
        for c in cells
        for a, b in zip(c["pairs"]["captured"]["rows"], c["pairs"]["padded"]["rows"])
    ]
    assert len(pairs) == 9 and all(
        a["arm_top"][:4] == b["arm_top"][:4] for a, b in pairs
    )
    assert "the same top two logits at each of the 9 flips" in d
    assert "No file compares their logits with each other." in d
    plain = (ROOT / "scripts" / "t4_vllm_plain.py").read_text()
    assert (
        'SHA = "6ce671738fd5297a247f2dac50e14238ed0ee4cf"' in plain
        and "(`6ce6717`)" in d
    )
    kag = (ROOT / "scripts" / "kaggle_vllm_compare.py").read_text()
    assert 'SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")' in kag


# --- 2026-12-14: the outcome ----------------------------------------------------

CORRECTIONS_BYTES = 10646
MERGED_COMMIT = "47fecd1b34f2a26b5bbc361d40dc50e3531bfe40"
SESSION = ROOT / "results" / "gprefill_default" / "session"
SUMMARY = ROOT / "results" / "gprefill_default" / "summary.json"


def _outcome() -> str:
    raw = (ROOT / "docs" / "gprefill_default_2.md").read_bytes()
    return " ".join(raw[CORRECTIONS_BYTES:].decode().split())


def test_the_doc_as_merged_is_a_byte_prefix():
    raw = (ROOT / "docs" / "gprefill_default_2.md").read_bytes()
    merged = subprocess.run(
        ["git", "show", f"{MERGED_COMMIT}:docs/gprefill_default_2.md"],
        cwd=ROOT, capture_output=True,
    ).stdout  # fmt: skip
    assert len(merged) == CORRECTIONS_BYTES and raw[:CORRECTIONS_BYTES] == merged
    assert _outcome().startswith("## 2026-12-14: the outcome")


def test_the_summary_is_the_scorer_on_the_session_at_the_pin():
    from bench.gprefill_default2_summary import summarize

    pin = None
    for line in (ROOT / "scripts" / "t4_gprefill_default.py").read_text().splitlines():
        if line.startswith("REF = "):
            pin = line.split('"')[1]
    rx_pin = json.loads((SESSION / "setup.result.json").read_text())["sha"]
    assert pin == "8852c74a0920" and rx_pin.startswith(pin)
    got = json.loads(json.dumps(summarize(str(SESSION), pin)))
    assert got == json.loads(SUMMARY.read_text())
    hits = sorted(k for k, v in got["items"].items() if v["hit"])
    assert hits == ["1", "2", "8", "9"] and got["decision"]["default"] == "stays"


def test_each_gate_block_is_its_cells():
    from bench.gprefill_diag import gate

    for run in ("session", "premerge_gate2"):
        g = json.loads(
            (ROOT / "results/gprefill_default" / run / "gp_gate2.json").read_text()
        )
        assert (
            json.loads(json.dumps(gate(g["cells"], g["gate"]["variable_unset"])))
            == g["gate"]
        )
        assert g["gate"]["all_pass"] is True


def test_the_outcome_states_what_the_files_show():
    s = json.loads(SUMMARY.read_text())
    cells, items, d = s["session"]["cells"], s["items"], _outcome()
    orders = ("vllm_first", "nanoserve_first")
    arms = ("vllm", "default", "eager")
    temps = [
        cells[c][o][a]["gpu"]["temp_c_max"] for c in cells for o in orders for a in arms
    ]
    assert f"reached {min(temps):.0f} to {max(temps):.0f} °C" in d
    ref = json.loads((ROOT / "results/fused_default/summary.json").read_text())
    rcells = (ref.get("session") or ref)["cells"]
    assert all(v["gpu"]["temp_c_max"] < 40 for c in rcells.values() for x in c.values()
               for v in x.values() if isinstance(v, dict) and "gpu" in v)  # fmt: skip
    clk = [cells["1"][o][a]["gpu"]["sm_mhz_mean_loaded"] for o in orders for a in arms]
    assert f"{min(clk):.0f} to {max(clk):.0f} MHz" in d
    slower = [
        1 - cells[c][o]["vllm"]["gpu"]["sm_mhz_mean_loaded"]
        / cells[c][o]["default"]["gpu"]["sm_mhz_mean_loaded"]
        for c in cells for o in orders
    ]  # fmt: skip
    assert (
        min(slower) > 0
        and f"(by {100 * min(slower):.0f}% to {100 * max(slower):.0f}%)" in d
    )
    i10 = items["10"]["got"]
    assert f"vLLM served {i10['1'][1]:.2f} and {i10['1'][0]:.2f}" in d
    assert f"{i10['8'][0]:.2f} at 8 and {i10['32'][0]:.2f} at 32" in d
    for c, o in (("1", "vllm_first"), ("1", "nanoserve_first")):
        x = cells[c][o]
        assert (
            f"{x['default']['ttft_p50_ms']:.1f}" in d
            and f"{x['vllm']['ttft_p50_ms']:.1f}" in d
        )
    assert "Four of ten." in d and "the default stays" in d
    assert (
        f"| 4 | TTFT p50 c1, default / vLLM: 0.92 to 1.08 | {items['4']['got']['1'][0]:.3f} | {items['4']['got']['1'][1]:.3f} | no |"
        in d
    )
    t = s["reported"]
    assert f"{t['1'][0]['same']} of {t['1'][0]['prompts']} prompts" in d
    assert f"{t['8'][1]['same']} and {t['8'][0]['same']} of 32 at 8" in d
    assert f"{t['32'][1]['same']} and {t['32'][0]['same']} of 32 at 32" in d


# --- 2026-12-14: corrections to the outcome -------------------------------------

OUTCOME_BYTES = 14966
OUTCOME_SHA256 = "30b29e4545888e5d686f78077f695488fe1f2ae73c52345a06506e36ddb395c2"


def _corrections() -> str:
    raw = (ROOT / "docs" / "gprefill_default_2.md").read_bytes()
    import hashlib

    assert hashlib.sha256(raw[:OUTCOME_BYTES]).hexdigest() == OUTCOME_SHA256
    return " ".join(raw[OUTCOME_BYTES:].decode().split())


def _cells():
    s = json.loads(SUMMARY.read_text())
    ref = json.loads((ROOT / "results/fused_default/summary.json").read_text())
    return s, s["session"]["cells"], (ref.get("session") or ref)["cells"]


def test_the_outcome_table_hit_column_and_the_row_call():
    s, _, _ = _cells()
    d = _outcome()
    table = (
        (ROOT / "docs" / "gprefill_default_2.md")
        .read_text()
        .split("## 2026-12-14: the outcome")[1]
    )
    seen = []
    for line in table.splitlines():
        if line.startswith("| ") and line[2:4].strip().isdigit():
            k = line[2:4].strip()
            hit = line.rstrip(" |").rsplit("| ", 1)[1]
            assert hit.startswith("yes") == s["items"][k]["hit"], line
            seen.append(k)
    assert seen == [str(i) for i in range(1, 11)]
    assert "It does not mark the row met against the 12-14 figures." in d
    readme = " ".join((ROOT / "README.md").read_text().split())
    assert "That figure is not called met." in readme
    assert "so that session did not decide the row" in readme
    assert "The prediction hit four of its ten items" in readme
    assert sum(v["hit"] for v in s["items"].values()) == 4


def test_the_corrections_hold():
    s, cells, ref = _cells()
    d = _corrections()
    assert d.startswith("## 2026-12-14: corrections to the outcome")
    O, k = ("vllm_first", "nanoserve_first"), "sm_mhz_mean_loaded"

    def clk(c, o, a, src=cells):
        return src[c][o][a]["gpu"][k]

    assert [cells["8"][o]["default_eager_apart"] for o in O] == [False, True]
    assert [cells["32"][o]["default_eager_apart"] for o in O] == [True, False]
    up32 = [100 * (clk("32", o, "default") / clk("32", o, "eager") - 1) for o in O]
    up8 = [100 * (clk("8", o, "eager") / clk("8", o, "default") - 1) for o in O]
    up1 = [100 * (clk("1", o, "eager") / clk("1", o, "default") - 1) for o in O]
    assert f"{up32[0]:.1f}% and {up32[1]:.1f}% above eager's" in d
    assert f"{up8[0]:.1f}% and {up8[1]:.1f}% above the default's" in d
    assert f"{up1[0]:.1f}% above in one order and {-up1[1]:.1f}% below" in d
    for cs, lo, hi in ((("1",), "0.48", "0.51"), (("8", "32"), "0.71", "0.79")):
        r = [
            clk(c, o, a) / clk(c, o, b, ref)
            for c in cs for o in O
            for a, b in (("vllm", "vllm"), ("default", "default"), ("eager", "unfused"))
        ]  # fmt: skip
        assert (f"{min(r):.2f}", f"{max(r):.2f}") == (lo, hi)
        assert f"{lo} to {hi}" in d
    below = [
        100 * (1 - clk(c, o, "vllm", ref) / clk(c, o, "default", ref))
        for c in ref
        for o in O
    ]
    assert min(below) > 0 and f"by {min(below):.1f}% to {max(below):.1f}%" in d
    t = {o: cells["1"][o] for o in O}
    r1 = {o: ref["1"][o] for o in O}
    for o in O:
        assert (
            f"{r1[o]['vllm']['ttft_p50_ms']:.1f}" in d
            and f"{t[o]['eager']['ttft_p50_ms']:.1f}" in d
        )
    v = [t[o]["vllm"]["ttft_p50_ms"] / r1[o]["vllm"]["ttft_p50_ms"] for o in O]
    n = [t[o]["eager"]["ttft_p50_ms"] / r1[o]["default"]["ttft_p50_ms"] for o in O]
    x = [t[o]["default"]["ttft_p50_ms"] / r1[o]["vllm"]["ttft_p50_ms"] for o in O]
    assert f"{v[0]:.2f} and {v[1]:.2f} times slower" in d
    assert f"{n[0]:.2f} and {n[1]:.2f} times" in d and min(v) > max(n)
    assert (
        f"would be {x[0]:.2f} and {x[1]:.2f} times, over the 1.10" in d
        and min(x) > 1.10
    )
    log = (SESSION / "logs/short_gp_vllm_first/vllm_c1.log").read_text()
    assert "EngineDeadError" in log
    assert all(
        r["errors"] == 0
        for c in s["session"]["cells"]["1"].values()
        for r in [c["vllm"]]
    )
