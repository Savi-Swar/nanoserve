"""The draft-length sweep (docs/draftk.md): per-server #kN in bench.compare,
the Kaggle phases that run it, and bench.draftk_summary's curve, pick and score."""

import importlib.util
import json
import os

import pytest

from bench import compare
from bench import draftk_summary as ds
from tests.test_readme_numbers import directed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _args(*argv):
    return compare.parse_args(list(argv))


# --------------------------------------------------------------------------
# bench.compare: #kN
# --------------------------------------------------------------------------
def test_draft_k_suffix_sets_the_length_for_that_server_only():
    args = _args(
        "--servers",
        "vllm_ngram#k12",
        "vllm_ngram",
        "nanoserve_spec#k16",
        "nanoserve_spec@longest2-4#k4",
        "nanoserve_spec",
        "--spec-engine",
        "spec_graph",
    )
    v12 = compare.server_spec("vllm_ngram#k12", args, 1)
    v = compare.server_spec("vllm_ngram", args, 1)
    n16 = compare.server_spec("nanoserve_spec#k16", args, 1)
    n4 = compare.server_spec("nanoserve_spec@longest2-4#k4", args, 1)
    n = compare.server_spec("nanoserve_spec", args, 1)
    cfg = json.loads(v12.cmd[v12.cmd.index("--speculative-config") + 1])
    base = json.loads(compare.DEFAULT_VLLM_SPEC)
    assert cfg == {**base, "num_speculative_tokens": 12}
    assert v.cmd[v.cmd.index("--speculative-config") + 1] == compare.DEFAULT_VLLM_SPEC
    assert n16.cmd[n16.cmd.index("--draft-k") + 1] == "16"
    assert n4.cmd[n4.cmd.index("--draft-k") + 1] == "4"
    assert n4.cmd[n4.cmd.index("--spec-lookup") + 1] == "longest2-4"
    assert "--draft-k" not in n.cmd
    # distinct names, so the cells stay apart and the summary can read k back
    assert (v12.name, v.name) == ("vllm/cuda+ngram+k12", "vllm/cuda+ngram")
    assert n16.name == "nanoserve/spec_graph+k16"
    assert n4.name == "nanoserve/spec_graph+k4+longest2-4"
    assert [ds.draft_k(s.name) for s in (v12, n16, n4)] == [12, 16, 4]
    # the overrides do not leak into the shared args
    assert args.draft_k == 0  # the default: serve.py decides
    assert args.vllm_spec_config == compare.DEFAULT_VLLM_SPEC


def test_draft_k_suffix_overrides_a_global_draft_k():
    args = _args("--servers", "nanoserve_spec#k12", "--draft-k", "6")
    s = compare.server_spec("nanoserve_spec#k12", args, 4)
    assert s.cmd[s.cmd.index("--draft-k") + 1] == "12"
    plain = compare.server_spec("nanoserve_spec", args, 4)
    assert plain.cmd[plain.cmd.index("--draft-k") + 1] == "6"


@pytest.mark.parametrize(
    "bad",
    [
        "nanoserve#k8",  # no speculation
        "vllm#k8",
        "vllm_ngram#8",
        "vllm_ngram#k",
        "vllm_ngram#k0",
        f"vllm_ngram#k{compare.DRAFT_K_MAX + 1}",
        "vllm_ngram#kx",
        "nanoserve_spec@sideways3#k8",
    ],
)
def test_bad_draft_k_suffixes_are_refused(bad):
    with pytest.raises(SystemExit):
        _args("--servers", bad)


def test_the_reference_row_is_the_first_vllm_ngram_entry(tmp_path, monkeypatch):
    """main picks the reference before any server starts: with only #kN
    entries it must still be vLLM n-gram, under the first entry's name."""
    seen = {}

    def stop(*a, **k):
        raise SystemExit(0)

    monkeypatch.setattr(compare, "preflight", lambda args: None)
    monkeypatch.setattr(compare, "environment", lambda args: {"load_avg_at_start": [0]})

    real = compare.server_spec

    def spy(which, args, C):
        spec = real(which, args, C)
        seen.setdefault("first", spec.name)
        stop()

    monkeypatch.setattr(compare, "server_spec", spy)
    with pytest.raises(SystemExit):
        compare.main(
            [
                "--servers",
                "vllm_ngram#k12",
                "nanoserve_spec#k16",
                "--workload",
                "grounded-edit",
                "--out",
                str(tmp_path / "r.json"),
            ]
        )
    assert seen["first"] == "vllm/cuda+ngram+k12"


# --------------------------------------------------------------------------
# the Kaggle phases
# --------------------------------------------------------------------------
def _kaggle(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    spec = importlib.util.spec_from_file_location(
        "kaggle_draftk", os.path.join(ROOT, "scripts", "kaggle_vllm_compare.py")
    )
    k = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k)
    cmds = []
    monkeypatch.setattr(
        k, "sh", lambda cmd, cwd=None, check=True: cmds.append(cmd) or 0
    )
    monkeypatch.setattr(k, "install_vllm", lambda: None)
    return k, cmds


def _servers(cmd):
    words = cmd.split()
    i = words.index("--servers") + 1
    out = []
    while not words[i].startswith("--"):
        out.append(words[i])
        i += 1
    return out


def test_tuning_pass_runs_every_length_twice_in_opposite_orders(monkeypatch):
    k, cmds = _kaggle(monkeypatch, NANOSERVE_DRAFTK_LIST="8,12,16")
    assert k.draftk_tune_phase() == 0
    assert len(cmds) == 2
    a, b = (_servers(c) for c in cmds)
    assert a == [
        "vllm_ngram#k8",
        "vllm_ngram#k12",
        "vllm_ngram#k16",
        "nanoserve_spec#k8",
        "nanoserve_spec#k12",
        "nanoserve_spec#k16",
    ]
    assert b == a[::-1]
    for c in cmds:
        assert "--runs 1 " in c
        assert "--concurrency 1 4 " in c
        assert "--workload grounded-edit" in c
        assert "--spec-engine spec_graph --spec-lookup earliest2-6" in c
        assert "--requests 32 --max-tokens 256 --warmup 8" in c
    assert "draftk_tune_t4_pass_a.json" in cmds[0]
    assert "draftk_tune_t4_pass_b.json" in cmds[1]
    # every server in a pass is parseable by bench.compare
    for s in a:
        compare.server_choice(s)


def test_scored_session_serves_the_frozen_picks_in_both_orders(monkeypatch):
    k, cmds = _kaggle(
        monkeypatch, NANOSERVE_DRAFTK_PICK="4=8/12,1=12/16", NANOSERVE_RUNS="5"
    )
    assert k.draftk_score_phase() == 0
    got = [(_servers(c), c.split("--concurrency ")[1].split()[0]) for c in cmds]
    assert got == [
        (["vllm_ngram#k12", "nanoserve_spec#k16"], "1"),
        (["nanoserve_spec#k16", "vllm_ngram#k12"], "1"),
        (["vllm_ngram#k8", "nanoserve_spec#k12"], "4"),
        (["nanoserve_spec#k12", "vllm_ngram#k8"], "4"),
    ]
    assert all("--runs 5 " in c for c in cmds)
    assert "draftk_score_t4_c1_vllm_first.json" in cmds[0]
    assert "draftk_score_t4_c4_nanoserve_first.json" in cmds[3]


def test_pick_parsing(monkeypatch):
    k, _ = _kaggle(monkeypatch)
    assert k.parse_draftk_pick("1=12/16,4=8/8") == {1: (12, 16), 4: (8, 8)}
    with pytest.raises(ValueError):
        k.parse_draftk_pick("")


def test_vllm_pin(monkeypatch):
    k, _ = _kaggle(monkeypatch, NANOSERVE_VLLM_PIN="0.34.0")
    assert k.VLLM_PIN == "0.34.0"
    src = open(os.path.join(ROOT, "scripts", "kaggle_vllm_compare.py")).read()
    assert 'f"vllm=={VLLM_PIN}" if VLLM_PIN else "vllm"' in src


# --------------------------------------------------------------------------
# bench.draftk_summary
# --------------------------------------------------------------------------
def _policy_fixture(tmp_path):
    """results/beat_policy_t4_*.json (the earliest2-6 session) with k8 names:
    a real served session at k=8 on both servers."""
    paths = []
    for o in ("vllm_first", "nanoserve_first"):
        with open(os.path.join(ROOT, "results", f"beat_policy_t4_{o}.json")) as f:
            d = json.load(f)
        d["cells"] = [c for c in d["cells"] if "recent3" not in c["server"]]
        for c in d["cells"]:
            c["server"] = (
                c["server"].replace("ngram", "ngram+k8")
                if c["server"].startswith("vllm")
                else c["server"].replace("spec_graph", "spec_graph+k8")
            )
        p = tmp_path / f"{o}.json"
        p.write_text(json.dumps(d))
        paths.append(str(p))
    return paths


def test_curve_reproduces_the_committed_step_counts(tmp_path):
    rows = {
        (r["family"], r["concurrency"]): r for r in ds.curve(_policy_fixture(tmp_path))
    }
    # README: at concurrency 1 nanoserve verified 1,738 times per run and vLLM
    # 1,803, 32 requests per run
    assert rows[("nanoserve", 1)]["steps_per_request"] == [1738 / 32] * 2
    assert rows[("vllm", 1)]["steps_per_request"] == [1803 / 32] * 2
    # vLLM's accepted counter overcounts (drafts past max_tokens)
    vb = rows[("vllm", 1)]
    assert vb["steps_per_request"][0] > 53.0  # by drafts
    n = rows[("nanoserve", 1)]
    assert n["runs"] == 6 and n["errors"] == 0
    assert round(n["tokens_per_step"][0], 2) == 4.70
    for r in rows.values():
        assert 10 < r["step_ms_mean"] < 60


def test_pick_takes_the_highest_mean_and_the_smaller_k_on_a_tie():
    rows = [
        {"family": "vllm", "concurrency": 1, "k": 8, "tokens_per_s_mean": 200.0},
        {"family": "vllm", "concurrency": 1, "k": 12, "tokens_per_s_mean": 210.0},
        {"family": "vllm", "concurrency": 1, "k": 16, "tokens_per_s_mean": 205.0},
        {"family": "nanoserve", "concurrency": 1, "k": 8, "tokens_per_s_mean": 230.0},
        {"family": "nanoserve", "concurrency": 1, "k": 16, "tokens_per_s_mean": 230.0},
        {"family": "nanoserve", "concurrency": 4, "k": 16, "tokens_per_s_mean": 1.0},
        {"family": "nanoserve", "concurrency": 4, "k": 12, "tokens_per_s_mean": 2.0},
    ]
    assert ds.pick(rows) == {1: {"nanoserve": 8, "vllm": 12}, 4: {"nanoserve": 12}}


def _score_file(tmp_path, name, c, n_runs, v_runs, n_first):
    cells = [
        {
            "server": "nanoserve/spec_graph+k16+earliest2-6",
            "concurrency": c,
            "runs": [{"tokens_per_s": t} for t in n_runs],
        },
        {
            "server": "vllm/cuda+ngram+k12",
            "concurrency": c,
            "runs": [{"tokens_per_s": t} for t in v_runs],
        },
    ]
    p = tmp_path / name
    p.write_text(json.dumps({"cells": cells if n_first else cells[::-1]}))
    return str(p)


@pytest.mark.parametrize(
    "n_runs, v_runs, verdict",
    [
        ([115, 116, 117], [99, 100, 101], "win"),  # 1.16, apart
        ([112, 113, 114], [99, 100, 101], "lead below target"),  # 1.13, apart
        ([101, 106, 111], [99, 100, 101], "level"),  # 1.06, touching ranges
        ([90, 91, 92], [99, 100, 101], "behind"),
    ],
)
def test_score_verdicts(tmp_path, n_runs, v_runs, verdict):
    paths = [
        _score_file(tmp_path, "c1_vllm_first.json", 1, n_runs, v_runs, False),
        _score_file(tmp_path, "c1_nanoserve_first.json", 1, n_runs, v_runs, True),
    ]
    res = ds.score(paths)
    assert res["concurrency"]["1"]["verdict"] == verdict
    assert res["win"] == (verdict == "win")


def test_a_win_needs_both_orders(tmp_path):
    one = [_score_file(tmp_path, "c1_vllm_first.json", 1, [120] * 3, [100] * 3, False)]
    res = ds.score(one)
    assert res["concurrency"]["1"]["verdict"] == "incomplete"
    assert not res["win"]
    two = one + [
        _score_file(
            tmp_path, "c1_nanoserve_first.json", 1, [112, 113, 114], [100] * 3, True
        )
    ]
    res = ds.score(two)
    assert res["concurrency"]["1"]["verdict"] == "lead below target"
    assert not res["win"]


def test_the_target_is_at_or_above_1_15(tmp_path):
    # exactly 1.15 with ranges apart counts; just under does not
    paths = [
        _score_file(tmp_path, "c1_vllm_first.json", 1, [115.0] * 3, [100.0] * 3, False),
        _score_file(
            tmp_path, "c1_nanoserve_first.json", 1, [115.0] * 3, [100.0] * 3, True
        ),
    ]
    assert ds.score(paths)["win"]
    paths[1] = _score_file(
        tmp_path, "c1_nanoserve_first.json", 1, [114.9] * 3, [100.0] * 3, True
    )
    assert not ds.score(paths)["win"]


# --------------------------------------------------------------------------
# the CPU replay behind docs/draftk.md's "Why"
# --------------------------------------------------------------------------
def _replay():
    with open(os.path.join(ROOT, "results", "draftk", "replay_cpu.json")) as f:
        return json.load(f)


def test_one_candidate_is_the_served_lookup():
    """candidates(n=1) is earliest2-6's draft, so the candidate replay at n=1
    counts what draft_sim counts for the served policy."""
    from bench import draft_sim, draftk_replay
    from server.spec_draft import match_lookup

    with open(draftk_replay.REFS) as f:
        refs = json.load(f)
    sub = {k: refs[k][:3] for k in ("prompt_ids", "output_ids")}
    for k in (8, 16):
        r = draftk_replay.replay_candidates(sub, k, 1)
        assert r["steps"] == draft_sim.score(sub, k)["earliest2-6"]["steps"]
        assert r["rows_per_step_tree"] == r["rows_per_step_flat"]
    ctx = sub["prompt_ids"][0] + sub["output_ids"][0][:40]
    assert list(draftk_replay.candidates(ctx, 8, 1)[0]) == match_lookup(
        ctx, 6, 2, 8, "earliest"
    )
    more = draftk_replay.candidates(ctx, 8, 4)
    assert len(set(more)) == len(more)


def test_the_doc_quotes_the_committed_replay():
    doc = open(os.path.join(ROOT, "docs", "draftk.md")).read()
    r = _replay()
    steps = r["steps_by_length"]
    row = " | ".join(
        f"{steps[str(k)]['earliest2-6']:,}" for k in (4, 8, 12, 16, 24, 32)
    )
    assert f"| steps per run | {row} |" in doc.replace("|---", "")
    assert steps["8"]["longest2-4"] == 1803 and "1,803" in doc
    assert f"{steps['16']['longest2-4']:,} at\nk=16" in doc or "1,431 at" in doc
    ratio = steps["16"]["earliest2-6"] / steps["8"]["earliest2-6"]
    assert f"{ratio:.3f} of the steps" in doc
    c = r["candidates"]
    assert (c["k16_n1"]["steps"], c["k16_n4"]["steps"]) == (1380, 1327)
    drop = 1 - c["k16_n4"]["steps"] / c["k16_n1"]["steps"]
    assert f"at most {100 * drop:.1f}%" in doc
    rows = c["k16_n4"]["rows_per_step_tree"] / c["k16_n1"]["rows_per_step_tree"]
    assert 1.55 < rows < 1.65  # "about 60% more rows"


def test_a_ratio_over_target_with_overlapping_ranges_is_not_a_win(tmp_path):
    # mean 1.15 over vLLM but one run inside vLLM's range: level, not a win
    paths = [
        _score_file(
            tmp_path, "c1_vllm_first.json", 1, [100, 115, 130], [99, 100, 101], False
        ),
        _score_file(
            tmp_path,
            "c1_nanoserve_first.json",
            1,
            [100, 115, 130],
            [99, 100, 101],
            True,
        ),
    ]
    res = ds.score(paths)
    assert res["concurrency"]["1"]["vllm_first"]["ratio"] == pytest.approx(1.15)
    assert res["concurrency"]["1"]["verdict"] == "level"
    assert not res["win"]


# --------------------------------------------------------------------------
# the prediction (docs/draftk.md): append-only, and quoting committed data
# --------------------------------------------------------------------------
# docs/draftk.md as pushed at 2a10b06, before the tuning pass ran
PREREG_BYTES = 6465
PREREG_SHA256 = "0beb7936bd1252a2c6c95843759c8ab36b1b09504e352a2147496c59473a0278"


def _doc():
    with open(os.path.join(ROOT, "docs", "draftk.md"), "rb") as f:
        return f.read()


# docs/draftk.md as pushed at 5f949d1: every addendum, before the outcome
FALLBACK_BYTES = 15065
FALLBACK_SHA256 = "dde912ce227812193663513ef3a3cdf170171127bc37fb5d57e92d478768523a"
# docs/draftk.md as pushed at 8d3e938: with the "version 2 started" addendum
STARTED_BYTES = 14177
STARTED_SHA256 = "1129fa04705b4953fc899cf5f4acec863698c6c99e1ba27b82148f0b5e90c6ed"
# docs/draftk.md as pushed at 1d2a876: with the re-push addendum
REPUSH_BYTES = 13201
REPUSH_SHA256 = "59d56b61c29d4aca0a5a7d73fe172085f1c16c9049fffd2361dd880c511b79b0"
# docs/draftk.md as merged at cd8a386: with the scoring addendum
SCORING_BYTES = 12190
SCORING_SHA256 = "c0c4e3d3d2080b632001994d013d02681bd9d4ad052afc332874ecfb285e86ec"
# docs/draftk.md as pushed at a6b163d: the tuning pass and the prediction
PRED_BYTES = 10920
PRED_SHA256 = "ed85a351a8261a8c3fa0c1acae3f888a7cae489a3bf15ce18654336c25158f9d"


def test_the_pre_registration_is_a_byte_prefix():
    import hashlib

    assert hashlib.sha256(_doc()[:PREREG_BYTES]).hexdigest() == PREREG_SHA256
    assert hashlib.sha256(_doc()[:PRED_BYTES]).hexdigest() == PRED_SHA256
    assert hashlib.sha256(_doc()[:SCORING_BYTES]).hexdigest() == SCORING_SHA256
    assert hashlib.sha256(_doc()[:FALLBACK_BYTES]).hexdigest() == FALLBACK_SHA256
    assert hashlib.sha256(_doc()[:STARTED_BYTES]).hexdigest() == STARTED_SHA256
    assert hashlib.sha256(_doc()[:REPUSH_BYTES]).hexdigest() == REPUSH_SHA256


def test_the_doc_quotes_the_committed_tuning_curve():
    doc = _doc().decode()
    block = doc.split("<!-- draftk-curve:start -->")[1].split(
        "<!-- draftk-curve:end -->"
    )[0]
    md = open(os.path.join(ROOT, "results", "draftk", "tune_curve.md")).read()
    assert block.strip() == md.strip()
    # and the committed curve is what the summary makes of the committed runs
    tune = os.path.join(ROOT, "results", "draftk", "tune")
    rows = ds.curve(
        [os.path.join(tune, f"draftk_tune_t4_pass_{p}.json") for p in ("a", "b")]
    )
    assert ds.render_curve(rows, ds.pick(rows)) == md


def test_the_frozen_picks_are_the_rule_applied():
    with open(os.path.join(ROOT, "results", "draftk", "tune_curve.json")) as f:
        cur = json.load(f)
    picks = {int(c): v for c, v in cur["picks"].items()}
    assert picks == ds.pick(cur["rows"])
    pick_env = ",".join(
        f"{c}={v['vllm']}/{v['nanoserve']}" for c, v in sorted(picks.items())
    )
    doc = _doc().decode()
    assert f"`NANOSERVE_DRAFTK_PICK={pick_env}`" in doc
    for c, v in picks.items():
        assert f"| {c} | {v['vllm']} | {v['nanoserve']} |" in doc
    # the tuning means quoted for the picks
    mean = {
        (r["family"], r["concurrency"], r["k"]): r["tokens_per_s_mean"]
        for r in cur["rows"]
    }
    for c in (1, 4):
        n = mean[("nanoserve", c, picks[c]["nanoserve"])]
        v = mean[("vllm", c, picks[c]["vllm"])]
        flat = " ".join(doc.split())  # the prose wraps
        assert f"{n / v:.3f}" in flat and f"{n:.1f} against {v:.1f}" in flat


def test_the_tuning_pass_texts_agree_everywhere():
    shas: dict[int, set] = {}
    for p in ("a", "b"):
        path = os.path.join(
            ROOT, "results", "draftk", "tune", f"draftk_tune_t4_pass_{p}.json"
        )
        with open(path) as f:
            d = json.load(f)
        assert d["complete"] and d["environment"]["git"] == "2a10b06"
        assert d["environment"]["vllm"] == "0.34.0"
        for c in d["cells"]:
            for r in c["runs"]:
                assert r["errors"] == 0
                for s in r["samples"]:
                    shas.setdefault(s["prompt_id"], set()).add(s["text_sha"])
    assert len(shas) == 32 and all(len(v) == 1 for v in shas.values())


def test_behind_needs_both_orders(tmp_path):
    # vLLM apart above in one order only: level, not behind
    paths = [
        _score_file(
            tmp_path, "c1_vllm_first.json", 1, [90, 91, 92], [99, 100, 101], False
        ),
        _score_file(
            tmp_path, "c1_nanoserve_first.json", 1, [95, 100, 105], [99, 100, 101], True
        ),
    ]
    assert ds.score(paths)["concurrency"]["1"]["verdict"] == "level"


# --------------------------------------------------------------------------
# predict: items 1-4 of the prediction, scored mechanically
# --------------------------------------------------------------------------
def _scored_from_tuning(tmp_path, k=12, edit=None):
    """Score-session-shaped files (one per concurrency and order, vLLM and
    nanoserve at k) cut from the committed tuning pass: pass a stands in for
    vllm_first, pass b for nanoserve_first."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    paths = []
    for p, order in (("a", "vllm_first"), ("b", "nanoserve_first")):
        path = os.path.join(
            ROOT, "results", "draftk", "tune", f"draftk_tune_t4_pass_{p}.json"
        )
        with open(path) as f:
            d = json.load(f)
        for c in (1, 4):
            cells = [
                x
                for x in d["cells"]
                if x["concurrency"] == c and ds.draft_k(x["server"]) == k
            ]
            assert len(cells) == 2
            out = {**d, "cells": json.loads(json.dumps(cells))}
            if edit:
                edit(out, c, order)
            q = tmp_path / f"draftk_score_t4_c{c}_{order}.json"
            q.write_text(json.dumps(out))
            paths.append(str(q))
    return paths


def test_predict_on_the_tuning_runs_holds_every_item(tmp_path):
    res = ds.predict(_scored_from_tuning(tmp_path), runs=1)
    assert res["complete"]
    assert {i: v["holds"] for i, v in res["items"].items()} == {
        "1": True,
        "2": True,
        "3": True,
        "4": True,
    }
    tps = res["items"]["3"]["tokens_per_step"]
    assert len(tps) == 8  # two servers x two concurrencies x two orders
    assert round(tps["nanoserve_c1_vllm_first"], 3) == 5.447
    assert round(tps["vllm_c4_nanoserve_first"], 3) == 5.204
    # item 4 pools both orders' runs at c1: here one run per order
    step = res["items"]["4"]["step_ms_c1_mean"]
    assert round(step["nanoserve"], 2) == 21.36 and round(step["vllm"], 2) == 20.25


def test_predict_misses(tmp_path):
    def slow_vllm(d, c, order):
        for cell in d["cells"]:
            if cell["server"].startswith("vllm"):
                for r in cell["runs"]:
                    r["tokens_per_s"] *= 0.8  # nanoserve ~1.26x, apart
                    for s in r["samples"]:
                        s["t_end"] = s["t_first"] + (s["t_end"] - s["t_first"]) * 1.25

    res = ds.predict(_scored_from_tuning(tmp_path / "a", edit=slow_vllm), runs=1)
    held = {i: v["holds"] for i, v in res["items"].items()}
    assert held == {"1": False, "2": False, "3": True, "4": False}

    def fewer_accepted(d, c, order):
        if c == 4 and order == "nanoserve_first":
            for cell in d["cells"]:
                if cell["server"].startswith("nanoserve"):
                    cell["spec_counters"]["nanoserve_spec_accepted_tokens_total"] -= 300

    res = ds.predict(_scored_from_tuning(tmp_path / "b", edit=fewer_accepted), runs=1)
    held = {i: v["holds"] for i, v in res["items"].items()}
    assert held == {"1": True, "2": True, "3": False, "4": True}

    # one order missing: nothing holds that needs both
    paths = [
        p for p in _scored_from_tuning(tmp_path / "c") if "c4_nanoserve_first" not in p
    ]
    res = ds.predict(paths, runs=1)
    assert not res["complete"]
    assert not res["items"]["1"]["holds"] and not res["items"]["2"]["holds"]
    assert not res["items"]["3"]["holds"]


def test_predict_bands_are_the_doc_s():
    flat = " ".join(_doc().decode().split())
    lo, hi = ds.PRED_RATIO
    assert f"{lo:.2f} to {hi:.2f} times vLLM's" in flat
    for fam, v in ds.PRED_TOKENS_PER_STEP.items():
        assert f"{v:.2f} for {dict(vllm='vLLM').get(fam, fam)}" in flat
    assert f"within {ds.PRED_TOKENS_PER_STEP_TOL:.2f}" in flat
    n, v = ds.PRED_STEP_MS_C1["nanoserve"], ds.PRED_STEP_MS_C1["vllm"]
    assert (
        f"{n[0]:.1f} to {n[1]:.1f} ms, and vLLM's {v[0]:.1f} to {v[1]:.1f} ms" in flat
    )


def test_predict_needs_both_concurrencies_and_every_run(tmp_path):
    every = _scored_from_tuning(tmp_path, edit=None)
    # c1 only (a session cut off before c4): complete is False, nothing holds
    c1 = [p for p in every if "_c1_" in p]
    res = ds.predict(c1, runs=1)
    assert not res["complete"]
    assert not any(v["holds"] for v in res["items"].values())
    # a run short of what the session was asked for: nothing holds either
    res = ds.predict(every, runs=2)
    assert not res["complete"]
    assert not any(v["holds"] for v in res["items"].values())
    # the scored session's shape, as the doc freezes it
    assert ds.PRED_CONCURRENCY == {"1", "4"} and ds.PRED_RUNS == 5
    assert "`NANOSERVE_RUNS=5`" in _doc().decode()


# --------------------------------------------------------------------------
# the outcome: two scored sessions, version 3 scored and version 2 alongside
# --------------------------------------------------------------------------
SESSIONS = {
    "version 3 (scored)": os.path.join(ROOT, "results", "draftk", "score_v3"),
    "version 2": os.path.join(ROOT, "results", "draftk", "score_v2"),
}


def _committed_outcome():
    with open(os.path.join(ROOT, "results", "draftk", "outcome.json")) as f:
        return json.load(f)


def _flat_doc():
    return " ".join(_doc().decode().split())


def test_outcome_compares_sessions(tmp_path):
    def slow_vllm(d, c, order):
        for cell in d["cells"]:
            if cell["server"].startswith("vllm"):
                for r in cell["runs"]:
                    r["tokens_per_s"] *= 0.8

    a = os.path.dirname(_scored_from_tuning(tmp_path / "a")[0])
    b = os.path.dirname(_scored_from_tuning(tmp_path / "b")[0])
    c = os.path.dirname(_scored_from_tuning(tmp_path / "c", edit=slow_vllm)[0])
    same = ds.outcome({"first": a, "second": b}, runs=1)
    assert same["scored"] == "first" and same["agree"]
    diff = ds.outcome({"first": a, "second": c}, runs=1)
    assert not diff["agree"]
    assert diff["sessions"]["first"]["items"]["2"]["holds"]
    assert not diff["sessions"]["second"]["items"]["2"]["holds"]
    md = ds.render_outcome(diff)
    assert "| Item | first | second |" in md and "| 2 | held | missed |" in md
    assert "| 1 | held | missed |" in md  # the slowed session is a win for nanoserve
    # one row per session, concurrency, order and server in the timing table
    assert len(diff["sessions"]["first"]["timing"]) == 8


def test_the_committed_outcome_is_the_summary_of_the_committed_sessions():
    out = ds.outcome(SESSIONS)
    assert json.loads(json.dumps(out)) == _committed_outcome()
    md = open(os.path.join(ROOT, "results", "draftk", "outcome.md")).read()
    assert ds.render_outcome(out) == md
    block = _doc().decode().split("<!-- draftk-outcome:start -->")[1]
    assert block.split("<!-- draftk-outcome:end -->")[0].strip() == md.strip()


def test_the_scored_sessions_ran_what_was_frozen():
    tune: dict[int, set] = {}
    for p in ("a", "b"):
        path = os.path.join(
            ROOT, "results", "draftk", "tune", f"draftk_tune_t4_pass_{p}.json"
        )
        with open(path) as f:
            for c in json.load(f)["cells"]:
                for r in c["runs"]:
                    for s in r["samples"]:
                        tune.setdefault(s["prompt_id"], set()).add(s["text_sha"])
    for name, d in SESSIONS.items():
        shas: dict[int, set] = {}
        for path in ds.session_files(d):
            with open(path) as f:
                j = json.load(f)
            env = j["environment"]
            assert j["complete"] and env["git"] == "cd8a386", (name, path)
            assert env["git_dirty"] is False and env["vllm"] == "0.34.0"
            assert env["gpu"].startswith("2x Tesla T4")
            assert j["args"]["runs"] == 5 and j["args"]["workload"] == "grounded-edit"
            assert sorted(ds.draft_k(c["server"]) for c in j["cells"]) == [12, 12]
            assert {ds.family(c["server"]) for c in j["cells"]} == {"nanoserve", "vllm"}
            for c in j["cells"]:
                cmd = " ".join(c["cmd"])
                assert "--tp" not in cmd and "tensor-parallel" not in cmd
                assert len(c["runs"]) == 5
                for r in c["runs"]:
                    assert r["errors"] == 0
                    for s in r["samples"]:
                        shas.setdefault(s["prompt_id"], set()).add(s["text_sha"])
        # one text per prompt, and it is the tuning pass's text
        assert shas == tune and all(len(v) == 1 for v in shas.values())
        with open(os.path.join(d, "kernel_log.json")) as f:
            log = "".join(r.get("data", "") for r in json.load(f))
        assert "git checkout -q cd8a386255bc593076424c46f039d2593fb206ac" in log
        assert "vllm==0.34.0" in log


def test_the_outcome_text_is_the_committed_outcome_s():
    out, flat = _committed_outcome(), _flat_doc()
    assert out["scored"] == "version 3 (scored)" and out["agree"]
    word = {True: "held", False: "missed"}
    said = {}
    for name, label in (
        ("version 3 (scored)", "Scored session (Kaggle version 3)"),
        ("version 2", "Version 2"),
    ):
        it = out["sessions"][name]["items"]
        said[name] = (
            f"{label}: item 1 {word[it['1']['holds']]}, item 2 {word[it['2']['holds']]}, "
            f"item 3 {word[it['3']['holds']]}, item 4 {word[it['4']['holds']]}."
        )
    first = f"**{said['version 3 (scored)']} {said['version 2']} The two sessions agree on every item.**"
    assert first in flat
    # the first thing under the heading
    assert flat.split("## Outcome (2026-12-13) ")[1].startswith(first)

    ratios = [
        v for s in out["sessions"].values() for v in s["items"]["2"]["ratios"].values()
    ]
    assert (
        f"serves {min(ratios):.2f} to {max(ratios):.2f} of vLLM's tokens per second"
        in flat
    )
    v3, v2 = (out["sessions"][n] for n in ("version 3 (scored)", "version 2"))
    r3, r2 = v3["items"]["2"]["ratios"], v2["items"]["2"]["ratios"]
    assert (
        f"Version 3's ratios are {r3['c1_vllm_first']:.3f} and {r3['c1_nanoserve_first']:.3f} at c1"
        in flat
    )
    assert (
        f"and {r3['c4_vllm_first']:.3f} and {r3['c4_nanoserve_first']:.3f} at c4, below it"
        in flat
    )
    assert (
        f"{r2['c1_vllm_first']:.3f} ({r2['c1_vllm_first']:.4f}, just under the band)"
        in flat
    )
    assert r2["c1_vllm_first"] < ds.PRED_RATIO[0] <= r3["c1_vllm_first"]
    assert (
        f"{r2['c1_nanoserve_first']:.3f} at c1, and {r2['c4_vllm_first']:.3f} in both orders at c4"
        in flat
    )
    assert f"{r2['c4_nanoserve_first']:.3f}" == f"{r2['c4_vllm_first']:.3f}"
    verdict = {
        n: {c: v["verdict"] for c, v in s["score"]["concurrency"].items()}
        for n, s in out["sessions"].items()
    }
    assert verdict == {
        "version 3 (scored)": {"1": "level", "4": "level"},
        "version 2": {"1": "behind", "4": "level"},
    }
    assert (
        "level at c1 and c4 in version 3, and behind at c1 and level at c4 in version 2"
        in flat
    )

    s3, s2 = v3["items"]["4"]["step_ms_c1_mean"], v2["items"]["4"]["step_ms_c1_mean"]
    assert (
        f"nanoserve's step takes {s3['nanoserve']:.2f} ms and vLLM's {s3['vllm']:.2f} ms in "
        f"version 3, and {s2['nanoserve']:.2f} and {s2['vllm']:.2f} ms in version 2"
        in flat
    )
    assert (
        f"{100 * (s3['nanoserve'] / s3['vllm'] - 1):.1f}% longer than vLLM's at c1 in version 3 "
        f"and {100 * (s2['nanoserve'] / s2['vllm'] - 1):.1f}% longer in version 2"
        in flat
    )
    tps = {
        fam: {
            v
            for s in out["sessions"].values()
            for k, v in s["items"]["3"]["tokens_per_step"].items()
            if k.startswith(fam)
        }
        for fam in ("nanoserve", "vllm")
    }
    assert all(len(v) == 1 for v in tps.values())
    n, v = next(iter(tps["nanoserve"])), next(iter(tps["vllm"]))
    assert f"commits {n:.3f} tokens per verify step against vLLM's {v:.3f}" in flat
    assert f"which is {100 * (1 - v / n):.1f}% fewer steps" in flat


def test_the_first_run_paragraph_is_the_files_():
    out, flat = _committed_outcome(), _flat_doc()
    t = [x for s in out["sessions"].values() for x in s["timing"]]

    def rng(vals):
        return f"{min(vals):.1f} to {max(vals):.1f}"

    def ttft(fam, c, runs):
        return [
            x["ttft_p50_ms"][i]
            for x in t
            if x["family"] == fam and x["concurrency"] == c
            for i in runs
        ]

    rest = range(1, 5)
    assert (
        f"first run's median time to first token is {rng(ttft('vllm', 1, [0]))} ms at c1 and "
        f"{rng(ttft('vllm', 4, [0]))} ms at c4" in flat
    )
    assert (
        f"it is {rng(ttft('vllm', 1, rest))} ms and {rng(ttft('vllm', 4, rest))} ms"
        in flat
    )
    assert (
        f"nanoserve's stays at {rng(ttft('nanoserve', 1, range(5)))} ms and "
        f"{rng(ttft('nanoserve', 4, range(5)))} ms on every run" in flat
    )
    # every vLLM first run is the slowest to first token of its cell
    for x in t:
        if x["family"] == "vllm":
            assert x["ttft_p50_ms"][0] > 1.3 * max(x["ttft_p50_ms"][1:])
    first, others = [], []
    for s in out["sessions"].values():
        c4 = s["score"]["concurrency"]["4"]
        for o in ds.ORDERS:
            ns, vs = c4[o]["nanoserve_tokens_per_s"], c4[o]["vllm_tokens_per_s"]
            assert min(ns) <= vs[0] <= max(ns)  # inside nanoserve's range
            first.append(vs[0])
            others += vs[1:]
    assert (
        f"level with nanoserve ({rng(first)} tok/s, inside nanoserve's range in all four cells)"
        in flat
    )
    assert f"its other runs are {rng(others)} tok/s" in flat
    # the tuning pass's vLLM cells were single, first runs
    with open(
        os.path.join(ROOT, "results", "draftk", "tune", "draftk_tune_t4_pass_a.json")
    ) as f:
        cells = [
            c for c in json.load(f)["cells"] if c["server"] == "vllm/cuda+ngram+k12"
        ]
    by_c = {c["concurrency"]: c["runs"] for c in cells}
    assert all(len(r) == 1 for r in by_c.values())
    assert (
        f"({by_c[1][0]['ttft_p50_ms']:.1f} and {by_c[4][0]['ttft_p50_ms']:.1f} ms to first token at k=12 in pass a)"
        in flat
    )


def test_the_sessions_table_is_the_files_():
    flat = _flat_doc()
    secs, stamp = {}, {}
    for v in (3, 2):
        d = os.path.join(ROOT, "results", "draftk", f"score_v{v}")
        with open(os.path.join(d, "kernel_log.json")) as f:
            secs[v] = json.load(f)[-1]["time"]
        with open(os.path.join(d, "draftk_score_t4_c1_vllm_first.json")) as f:
            stamp[v] = json.load(f)["environment"]["date"]
    assert f"| Kernel log | {secs[3]:,.0f} s | {secs[2]:,.0f} s |" in flat
    assert stamp == {3: "2026-12-13T22:24+00:00", 2: "2026-12-13T18:51+00:00"}
    assert "| First cell stamped | 22:24Z | 18:51Z |" in flat
    assert (
        f"{secs[2] / 3600:.2f} h for version 2 and {secs[3] / 3600:.2f} h for version 3"
        in flat
    )


def test_the_readme_quotes_the_committed_outcome():
    out = _committed_outcome()
    readme = " ".join(open(os.path.join(ROOT, "README.md")).read().split())
    v3, v2 = (out["sessions"][n] for n in ("version 3 (scored)", "version 2"))
    r3, r2 = v3["items"]["2"]["ratios"], v2["items"]["2"]["ratios"]

    def down(v):  # our share of vLLM's tokens/s rounds down in README.md
        return directed(v, "{:.3f}", "down")

    assert (
        f"nanoserve served {down(r3['c1_vllm_first'])} and {down(r3['c1_nanoserve_first'])} of vLLM's "
        f"tokens per second at concurrency 1 and {down(r3['c4_vllm_first'])} and "
        f"{down(r3['c4_nanoserve_first'])} at 4; in the second, {down(r2['c1_vllm_first'])} and "
        f"{down(r2['c1_nanoserve_first'])}, and {down(r2['c4_vllm_first'])} and "
        f"{down(r2['c4_nanoserve_first'])}." in readme
    )
    c1 = [r[k] for r in (r3, r2) for k in r if k.startswith("c1")]
    c4 = [r[k] for r in (r3, r2) for k in r if k.startswith("c4")]
    assert (
        f"nanoserve at {down(min(c1))} to {down(max(c1))} of vLLM at concurrency 1 and "
        f"{down(min(c4))} to {down(max(c4))} at 4" in readme
    )
    # a held item is claimed only where it held in both sessions
    held = {
        i: all(s["items"][i]["holds"] for s in out["sessions"].values()) for i in "1234"
    }
    assert held == {"1": True, "2": False, "3": True, "4": True}
    assert (
        "missed on the low side; its other three items held in both sessions" in readme
    )
    assert not any(
        s["score"]["concurrency"][c]["verdict"] == "win"
        for s in out["sessions"].values()
        for c in ("1", "4")
    )
    assert "No cell is a win." in readme
    s3, s2 = v3["items"]["4"]["step_ms_c1_mean"], v2["items"]["4"]["step_ms_c1_mean"]
    # how much longer our step is rounds up in README.md
    longer3 = directed(100 * (s3["nanoserve"] / s3["vllm"] - 1), "{:.1f}", "up")
    longer2 = directed(100 * (s2["nanoserve"] / s2["vllm"] - 1), "{:.1f}", "up")
    assert f"its step is {longer3}% and {longer2}% longer" in readme
    t = [
        x
        for s in out["sessions"].values()
        for x in s["timing"]
        if x["family"] == "vllm" and x["concurrency"] == 1
    ]
    first = [x["ttft_p50_ms"][0] for x in t]
    rest = [v for x in t for v in x["ttft_p50_ms"][1:]]
    # directions as tests/readme_numbers.json records them: vLLM is the
    # baseline, so every one of its TTFTs rounds in its favour, down
    assert (
        f"falls from {directed(min(first), '{:.1f}', 'down')} to "
        f"{directed(max(first), '{:.1f}', 'down')} ms to "
        f"{directed(min(rest), '{:.1f}', 'down')} to "
        f"{directed(max(rest), '{:.1f}', 'down')} ms at concurrency 1" in readme
    )


def _edit_tokens(factor, fam="vllm", only=None):
    """Scale one server's tokens/s (and nothing else) in the files `only`
    selects (all of them by default)."""

    def edit(d, c, order):
        if only and not only(c, order):
            return
        for cell in d["cells"]:
            if ds.family(cell["server"]) == fam:
                for r in cell["runs"]:
                    r["tokens_per_s"] *= factor

    return edit


def _edit_accepted(d, c, order):
    if c == 4 and order == "nanoserve_first":
        for cell in d["cells"]:
            if ds.family(cell["server"]) == "nanoserve":
                cell["spec_counters"]["nanoserve_spec_accepted_tokens_total"] -= 300


def _edit_step_time(d, c, order):
    # longer decode per request at c1, tokens/s as recorded: step time only
    if c == 1:
        for cell in d["cells"]:
            if ds.family(cell["server"]) == "nanoserve":
                for r in cell["runs"]:
                    for s in r["samples"]:
                        s["t_end"] = s["t_first"] + (s["t_end"] - s["t_first"]) * 1.25


@pytest.mark.parametrize(
    "base, other, item",
    [
        # both miss item 2 (1.10 and 1.26 times vLLM); only the second is a win
        (_edit_tokens(1 / 1.10), _edit_tokens(1 / 1.26), "1"),
        # in the band against 1.08: no win either way
        (None, _edit_tokens(1 / 1.08), "2"),
        (None, _edit_accepted, "3"),
        (None, _edit_step_time, "4"),
    ],
)
def test_agree_is_false_when_one_item_differs(tmp_path, base, other, item):
    a = os.path.dirname(_scored_from_tuning(tmp_path / "a", edit=base)[0])
    b = os.path.dirname(_scored_from_tuning(tmp_path / "b", edit=other)[0])
    out = ds.outcome({"first": a, "second": b}, runs=1)
    held = {
        n: {i: v["holds"] for i, v in s["items"].items()}
        for n, s in out["sessions"].items()
    }
    differing = [i for i in "1234" if held["first"][i] != held["second"][i]]
    assert differing == [item], held
    assert not out["agree"]
    same = ds.outcome({"first": b, "second": b}, runs=1)
    assert same["agree"]


def test_card_pools_the_clock_per_server_and_concurrency(tmp_path):
    def clocks(d, c, order):
        for cell in d["cells"]:
            nano = ds.family(cell["server"]) == "nanoserve"
            for r in cell["runs"]:
                g = r["gpu_during"]
                if c == 1:  # apart: 900 and 910 against 1,000 and 1,020
                    g["sm_mhz_mean"] = (
                        (900.0 if order == "vllm_first" else 910.0)
                        if nano
                        else (1000.0 if order == "vllm_first" else 1020.0)
                    )
                else:  # overlapping: 1,000 and 1,100 against 1,050 and 1,150
                    g["sm_mhz_mean"] = (
                        (1000.0 if order == "vllm_first" else 1100.0)
                        if nano
                        else (1050.0 if order == "vllm_first" else 1150.0)
                    )
                g["power_w_mean"] = 60.0 if nano else 70.0
                g["throttle_seen"] = ["sw_power_cap"] if order == "vllm_first" else []
                g["throttle_share"] = 0.5 if order == "vllm_first" else 0.0

    rows = ds.card(_scored_from_tuning(tmp_path, edit=clocks))
    by = {(r["concurrency"], r["family"]): r for r in rows}
    assert len(rows) == 4 and all(r["runs"] == 2 for r in rows)
    n1, v1 = by[(1, "nanoserve")], by[(1, "vllm")]
    assert (n1["sm_mhz_min"], n1["sm_mhz_mean"], n1["sm_mhz_max"]) == (
        900.0,
        905.0,
        910.0,
    )
    assert n1["clock_ratio"] == v1["clock_ratio"] == pytest.approx(905 / 1010)
    assert n1["clock_apart"] and v1["clock_apart"]
    n4 = by[(4, "nanoserve")]
    assert n4["clock_ratio"] == pytest.approx(1050 / 1100) and not n4["clock_apart"]
    assert n1["power_w_mean"] == 60.0 and v1["power_w_mean"] == 70.0
    assert n1["throttle_seen"] == ["sw_power_cap"]
    assert (n1["throttle_share_min"], n1["throttle_share_max"]) == (0.0, 0.5)


def test_the_card_paragraph_is_the_files_():
    out, flat = _committed_outcome(), _flat_doc()
    rows = [r for s in out["sessions"].values() for r in s["card"]]
    assert len(rows) == 8 and all(r["runs"] == 10 for r in rows)
    assert all(r["throttle_seen"] == ["sw_power_cap"] for r in rows)
    assert all(r["clock_apart"] and r["clock_ratio"] < 1 for r in rows)
    lo = min(r["throttle_share_min"] for r in rows)
    hi = max(r["throttle_share_max"] for r in rows)
    assert (
        f"`sw_power_cap` in {100 * lo:.0f}% to {100 * hi:.0f}% of the samples" in flat
    )
    watts = [r["power_w_mean"] for r in rows]
    assert f"at {min(watts):.0f} to {max(watts):.0f} W for either server" in flat
    ratios = [r["clock_ratio"] for r in rows]
    assert (
        f"was {min(ratios):.3f} to {max(ratios):.3f} of the clock during vLLM's" in flat
    )
    below = f"{100 * (1 - max(ratios)):.0f}% to {100 * (1 - min(ratios)):.0f}%"
    assert f"the card clocking nanoserve {below} lower" in flat
    assert (
        f"the card ran nanoserve {below} slower than vLLM under its power cap" in flat
    )
    # the tuning files hold the reading under load too
    with open(
        os.path.join(ROOT, "results", "draftk", "tune", "draftk_tune_t4_pass_a.json")
    ) as f:
        tune = json.load(f)
    assert all(
        r["gpu_during"]["sm_mhz_mean"] > 0 for c in tune["cells"] for r in c["runs"]
    )
    # version 2's machine against version 3's, cell by cell and server by server
    v3, v2 = (
        out["sessions"][n]["score"]["concurrency"]
        for n in ("version 3 (scored)", "version 2")
    )
    gain = [
        100 * (sum(v2[c][o][k]) / sum(v3[c][o][k]) - 1)
        for c in ("1", "4")
        for o in ds.ORDERS
        for k in ("nanoserve_tokens_per_s", "vllm_tokens_per_s")
    ]
    assert (
        f"tokens per second were {min(gain):.1f}% to {max(gain):.1f}% above version 3's"
        in flat
    )
    card = {
        n: {(r["concurrency"], r["family"]): r["sm_mhz_mean"] for r in s["card"]}
        for n, s in out["sessions"].items()
    }
    assert all(
        card["version 2"][k] > card["version 3 (scored)"][k] for k in card["version 2"]
    )
    readme = " ".join(open(os.path.join(ROOT, "README.md")).read().split())
    # the clock ratio (nanoserve's clock against vLLM's) rounds up in README.md
    assert (
        f"its clock during nanoserve's runs was {directed(min(ratios), '{:.3f}', 'up')} "
        f"to {directed(max(ratios), '{:.3f}', 'up')} of its clock "
        "during vLLM's" in readme
    )
