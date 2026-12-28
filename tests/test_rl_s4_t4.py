"""RL session 4's scorer (bench/rl_s4_summary.py) on synthetic session
outputs: every item's edges, every verdict, and the kernel's settings
against the prediction (docs/rl_s4_t4.md) and rl/interp.py."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import random

import numpy as np
import pytest

from bench import rl_s4_summary as s
from rl import interp

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/rl_s4_t4.md"
SHA = "b" * 40
N = 400  # problems in the synthetic probe and evaluation lists
NEWLY = 300  # of them solved at step 100 and not at step 0


@pytest.fixture(autouse=True)
def _fast_bootstrap(monkeypatch):
    monkeypatch.setattr(s, "BOOT", 300)


def _curve(peak_layer: int, height: float) -> list[float]:
    """A probe signal that rises to `height` at `peak_layer` and stays."""
    return [height * min(1.0, ly / max(1, peak_layer)) for ly in range(s.PROBE_LAYERS)]


def _probe(y_base, y_trained, sig_base, sig_trained, seed=0):
    rng = random.Random(seed)
    recs = []
    for model, y, sig in (
        ("base", y_base, sig_base),
        ("trained", y_trained, sig_trained),
    ):
        sets = [("real", y)] + [
            (f"shuffle{k}", interp.shuffled(y, 1000 + k)) for k in range(s.SHUFFLES)
        ]
        for lab, yy in sets:
            for ly in range(s.PROBE_LAYERS):
                if lab == "real":
                    sc = [sig[ly] * v + rng.gauss(0, 1) for v in yy]
                else:
                    sc = [rng.gauss(0, 1) for _ in yy]
                recs.append(
                    {"model": model, "labels": lab, "layer": ly, "y": yy, "scores": sc}
                )
    return recs


def _patch(
    n=300, base=3, trained=297, all_layers=0.95, rec=None, randoms=0.2, stop=None
):
    """Patch records; rec(layers) -> recovery for each window (default: a
    window recovers 0.12 per layer it holds from 12 up)."""
    rec = rec or (lambda ls: 0.12 * sum(1 for x in ls if x >= 12))

    def r(kind, layers, frac, width=None):
        solved = int(round(base + frac * (trained - base)))
        correct = [1] * solved + [0] * (n - solved)
        return {"kind": kind, "layers": list(layers), "width": width,
                "solved": solved, "correct": correct}  # fmt: skip

    recs = [
        r("base", (), 0.0),
        r("trained", tuple(range(24)), 1.0),
        r("all_layers", tuple(range(24)), all_layers),
    ]
    recs[0]["solved"], recs[0]["correct"] = base, [1] * base + [0] * (n - base)
    found = None
    for group in interp.windows(24):
        w = len(group[0])
        best = 0.0
        for win in group:
            x = min(1.0, rec(win))
            recs.append(r("window", win, x, w))
            best = max(best, recs[-1]["solved"] - base)
        if (best) / (trained - base) >= 0.5:
            found = w
            break
    done = {
        "stopped": stop or ("done" if found else "no width reached half"),
        "width": found,
    }
    if found and stop is None:
        for st in interp.random_sets(24, found, interp.RANDOM_SETS, 0):
            recs.append(r("random", st, randoms, found))
    return recs, {"indices": list(range(n)), "n": n}, done


def _run(
    acc100=0.53,
    share_rel=None,
    sig_base=None,
    sig_trained=None,
    patch=None,
    **kw,
):
    perm = list(range(N))
    random.Random(1).shuffle(perm)
    yb, yt = [0] * N, [0] * N
    for i in perm[:60]:
        yb[i] = yt[i] = 1
    for i in perm[60 : 60 + NEWLY]:
        yt[i] = 1  # the newly solved set
    rel = share_rel or [0.010 + 0.0002 * i for i in range(24)]
    p_recs, p_set, p_done = patch or _patch()
    p_set = {**p_set, "indices": s.newly_solved(yb, yt)}
    assert len(p_set["indices"]) == p_set["n"] == NEWLY
    run = {
        "setup": {
            "sha": SHA,
            "sha_pinned": SHA,
            "dirty": "",
            "gpu": "Tesla T4",
            "gpus": "2",
        },
        "tests": {"ok": True, "rc": 0},
        "dry_part": {"rc": 0},
        "train": {"rc": 0, "ckpt_bytes": 1_976_000_000},
        "weights_part": {"rc": 0},
        "probe_part": {"rc": 0},
        "patch_part": {"rc": 0},
        "steps": [{"step": i} for i in range(100)],
        "evals": [
            {
                "step": 0,
                "set": "gsm8k",
                "accuracy": 0.3806,
                "n": 1319,
                "ci95": [0.355, 0.406],
                "correct": yb,
            },
            {
                "step": 100,
                "set": "gsm8k",
                "accuracy": acc100,
                "n": 1319,
                "ci95": [acc100 - 0.027, acc100 + 0.027],
                "correct": yt,
            },
        ],  # fmt: skip
        "weights": {
            "layers": [
                {"layer": i, "attn": r, "mlp": r, "norm": 0.0, "attn_mlp": r}
                for i, r in enumerate(rel)
            ],
            "other": {"model.embed_tokens.weight": {"rel": 0.001}},
        },
        "probe": _probe(
            yb, yt, sig_base or _curve(14, 2.5), sig_trained or _curve(14, 2.5)
        ),
        "patch": p_recs,
        "patch_set": p_set,
        "patch_done": p_done,
    }
    for k, v in kw.items():
        run[k] = v
    return run


def test_a_clean_session_holds_every_item():
    out = s.score(_run())
    assert out["items"] == {str(i): True for i in range(1, 11)}, out["items"]
    assert out["verdict"] == "writes the answer out better"
    assert out["part2"]["reading"] == "no shift"
    assert out["part3"]["width"] == 6
    # widths-6 windows at 12, 14, 16 and 18 tie at 0.72: the earliest wins
    assert out["part3"]["best_window_start"] == 12
    assert out["part3"]["best_window"] == list(range(12, 18))
    assert all(out["ran"].values())
    assert "reading" not in out["part1"]


@pytest.mark.parametrize(
    "acc,held", [(0.49, True), (0.4899, False), (0.57, True), (0.5701, False)]
)
def test_item_2_band_edges(acc, held):
    assert s.score(_run(acc100=acc))["items"]["2"] is held


def test_part1_share():
    even = [0.01] * 24
    out = s.score(_run(share_rel=even))
    assert out["part1"]["share"] == pytest.approx(0.25)
    assert out["items"]["3"] is False
    conc = [0.01] * 18 + [0.04] * 6  # top six hold 0.24 / 0.42
    out = s.score(_run(share_rel=conc))
    assert out["part1"]["share"] == pytest.approx(0.24 / 0.42)
    assert out["items"]["3"] is False
    assert out["part1"]["top_quarter"] == list(range(18, 24))


@pytest.mark.parametrize(
    "hi,held", [(0.36, True), (0.3601, False), (0.26, True), (0.2599, False)]
)
def test_item_3_band_edges(hi, held):
    # six layers at x, eighteen at 1: share = 6x / (6x + 18)
    x = 18 * hi / (6 * (1 - hi))
    rel = [1.0] * 18 + [x] * 6
    out = s.score(_run(share_rel=rel))
    assert out["part1"]["share"] == pytest.approx(hi)
    assert out["items"]["3"] is held


def test_item_4_needs_both_probes_above_their_controls():
    flat = [0.0] * s.PROBE_LAYERS
    out = s.score(_run(sig_trained=flat))
    assert out["part2"]["beats_control"] == {"base": True, "trained": False}
    assert out["items"]["4"] is False


def test_an_earlier_shift_is_read_as_knowing_earlier():
    out = s.score(_run(sig_base=_curve(18, 3.0), sig_trained=_curve(6, 3.0)))
    p2 = out["part2"]
    assert p2["shift"] <= -2 and p2["shift_ci95"][1] < 0
    assert p2["reading"] == "earlier" and out["items"]["5"] is False
    assert out["verdict"] == "knows the answer earlier"


def test_a_later_shift_is_mixed():
    out = s.score(_run(sig_base=_curve(6, 3.0), sig_trained=_curve(18, 3.0)))
    assert out["part2"]["reading"] == "later" and out["verdict"] == "mixed"


def test_l90_by_hand():
    assert s.l90([0.5, 0.6, 0.7, 0.68]) == 2
    assert s.l90([0.5, 0.69, 0.7, 0.6]) == 1  # 0.19 >= 0.9 * 0.2
    assert s.l90([0.5, 0.4, 0.5]) is None


def test_auc_matches_the_analysis_code():
    rng = random.Random(3)
    for _ in range(20):
        y = [int(rng.random() < 0.4) for _ in range(40)]
        sc = [round(rng.gauss(0, 1), 1) for _ in y]  # ties on purpose
        assert s.auc(sc, y) == pytest.approx(interp.auc(sc, y))


def test_probe_labels_must_be_the_runs_own_evaluations():
    run = _run()
    run["evals"][1]["correct"] = list(reversed(run["evals"][1]["correct"]))
    out = s.score(run)
    assert out["part2"]["reading"] == "not measured"
    assert out["verdict"] == "not measured"


def test_an_incomplete_probe_is_not_measured():
    run = _run()
    run["probe"] = run["probe"][:-1]
    out = s.score(run)
    assert out["ran"]["probe complete"] is False
    assert out["items"]["1"] is False and out["verdict"] == "not measured"


@pytest.mark.parametrize(
    "trained,base,held",
    [(285, 3, True), (284, 3, False), (297, 15, True), (297, 16, False)],
)
def test_item_6_anchor_edges(trained, base, held):
    out = s.score(_run(patch=_patch(base=base, trained=trained)))
    assert out["items"]["6"] is held


def test_item_7_all_layers_edge():
    assert s.score(_run(patch=_patch(all_layers=0.86)))["items"]["7"] is True
    assert s.score(_run(patch=_patch(all_layers=0.80)))["items"]["7"] is False


@pytest.mark.parametrize(
    "per,width",
    [(0.6, 1), (0.26, 2), (0.13, 4), (0.09, 6), (0.07, 8), (0.05, 12)],
)
def test_item_8_reads_the_narrowest_width_at_half(per, width):
    out = s.score(
        _run(patch=_patch(rec=lambda ls: per * sum(1 for x in ls if x >= 12)))
    )
    assert out["part3"]["width"] == width
    assert out["items"]["8"] is (4 <= width <= 12)


def test_a_window_in_the_first_half_is_mixed():
    out = s.score(
        _run(patch=_patch(rec=lambda ls: 0.12 * sum(1 for x in ls if x < 12)))
    )
    assert out["part3"]["reading"] == "first half" and out["items"]["9"] is False
    assert out["part3"]["best_window_start"] < 12
    assert out["verdict"] == "mixed"


def test_item_10_needs_the_window_above_every_random_set():
    out = s.score(_run(patch=_patch(randoms=0.75)))
    assert out["items"]["10"] is False
    recs, pset, done = _patch()
    recs = [r for r in recs if r["kind"] != "random"][:]  # no controls drawn
    out = s.score(_run(patch=(recs, pset, done)))
    assert out["items"]["10"] is False


def test_no_width_reaching_half_is_read_and_not_a_window():
    out = s.score(_run(patch=_patch(rec=lambda ls: 0.01 * len(ls))))
    p3 = out["part3"]
    assert p3["width"] is None and p3["reading"] == "no width reached half"
    assert out["items"]["8"] is False and out["items"]["9"] is False
    assert out["verdict"] == "mixed"


def test_a_part_3_cut_by_its_deadline_is_not_measured():
    recs, pset, _ = _patch()
    cut = [r for r in recs if r["kind"] != "random"][:20]
    out = s.score(_run(patch=(cut, pset, {"stopped": "deadline", "width": None})))
    assert out["ran"]["patch finished"] is False
    assert out["verdict"] == "not measured"


@pytest.mark.parametrize(
    "key,change",
    [
        ("setup", {"dirty": " M rl/interp.py"}),
        ("setup", {"sha": "c" * 40}),
        ("setup", {"sha": "abc", "sha_pinned": "abc"}),
        ("setup", {"gpus": "1"}),
        ("tests", {"ok": False}),
        ("train", {"rc": 124}),
        ("train", {"ckpt_bytes": 0}),
        ("weights_part", {"rc": 1}),
        ("probe_part", {"rc": 124}),
        ("patch_part", {"rc": 1}),
    ],
)
def test_item_1_fails_on_any_broken_part(key, change):
    run = _run()
    run[key] = {**run[key], **change}
    out = s.score(run)
    assert out["items"]["1"] is False and out["verdict"] == "not measured"


def test_item_1_needs_100_steps_and_both_evaluations():
    run = _run()
    run["steps"] = run["steps"][:99]
    assert s.score(run)["items"]["1"] is False
    run = _run()
    run["evals"] = run["evals"][:1]
    out = s.score(run)
    assert out["items"]["1"] is False and out["items"]["2"] is False


def test_load_dir_reads_a_session_output(tmp_path):
    run = _run()
    names = {
        "setup": "setup.result.json", "tests": "tests.result.json",
        "train": "train.result.json", "weights_part": "weights.result.json",
        "probe_part": "probe.result.json", "patch_part": "patch.result.json",
        "weights": "interp/weights.json", "patch_set": "interp/patch_set.json",
        "patch_done": "interp/patch_done.json", "dry_part": "dry.result.json",
    }  # fmt: skip
    for k, rel in names.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(json.dumps(run[k]))
    for k, rel in (("steps", "train/steps.jsonl"), ("evals", "train/evals.jsonl"),
                   ("probe", "interp/probe.jsonl"), ("patch", "interp/patch.jsonl")):  # fmt: skip
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("".join(json.dumps(r) + "\n" for r in run[k]))
    assert s.score(s.load_dir(str(tmp_path))) == s.score(run)


def test_the_summary_is_plain_json(tmp_path, capsys):
    out = s.score(_run())
    assert json.loads(json.dumps(out)) == json.loads(json.dumps(out, default=str))
    assert all(type(v) is bool for v in out["items"].values())
    assert all(type(v) is bool for v in out["part2"]["beats_control"].values())


def test_the_bootstrap_is_seeded():
    run = _run()
    assert s.score(run)["part2"] == s.score(run)["part2"]


# ---------------------------------------------------------------- the kernel


def _kernel():
    spec = importlib.util.spec_from_file_location(
        "k4", ROOT / "scripts/kaggle_rl_s4.py"
    )
    k = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k)
    return k


def test_the_scorer_and_the_analysis_agree_on_the_search():
    assert s.WIDTHS == interp.WIDTHS
    assert s.RANDOM_SETS == interp.RANDOM_SETS
    assert s.SHUFFLES == interp.SHUFFLES
    assert s.HALF == interp.HALF
    assert interp.OUTER == 5 and interp.INNER == 3
    assert interp.LAMS == (0.01, 0.1, 1.0, 10.0)


def test_the_kernel_runs_the_predicted_configuration():
    k = _kernel()
    a = k.train_args("/o/train", k.COMMON.format(model="M"), k.DEADLINE_S)
    for flag in (
        "--steps 100", "--lr 3e-6", "--seed 0", "--eval-at 0,100",
        "--save-at 100", "--save-dtype fp32", "--save-dir /tmp/ckpt",
        "--reward exact", "--backend nanoserve", "--train-device cuda:0",
        "--roll-device cuda:1", "--prompts 64", "--group 8",
        "--max-tokens 512", "--temperature 1.0",
    ):  # fmt: skip
        assert flag in a, flag
    assert "--math500" not in a  # the scorer reads GSM8K only
    assert k.SEED == "0" and k.CKPT.startswith("/tmp/")
    assert not k.CKPT.startswith("/kaggle/working")
    assert k.SESSION_S == k.SETUP_S + sum(k.CAPS_S.values())
    assert k.SESSION_S <= 6.0 * 3600 and 8.2 + k.SESSION_S / 3600 <= 15
    assert k.CAPS_S["train"] - k.DEADLINE_S >= 600  # room for the last evaluation
    for f in ("tests/test_rl_interp.py", "tests/test_rl_s4_t4.py"):
        assert f in k.TESTS


def test_the_kernel_wires_each_analysis_part():
    k = _kernel()
    w = k.interp_args("weights", "M", "/o/train/evals.jsonl", 600)
    assert w.startswith("weights ") and "--trained /tmp/ckpt/policy_step100.pt" in w
    assert "--evals" not in w
    p = k.interp_args("probe", "M", "/o/train/evals.jsonl", 2400)
    assert "--evals /o/train/evals.jsonl" in p and "--device cuda:0" in p
    q = k.interp_args("patch", "M", "/o/train/evals.jsonl", 5400)
    assert "--roll-device cuda:1" in q and "--eval-tokens 512" in q
    assert f"--deadline-s {5400 - k.PATCH_MARGIN_S}" in q
    # the arguments parse in the analysis CLI as written
    for a in (w, p, q):
        ns = interp.parser().parse_args(a.split())
        assert ns.trained == "/tmp/ckpt/policy_step100.pt" and ns.seed == 0
    assert interp.parser().parse_args(q.split()).deadline_s == 5400 - k.PATCH_MARGIN_S


def test_the_kernel_refuses_a_short_sha(monkeypatch):
    k = _kernel()
    monkeypatch.setattr(k, "SHA", "abc")
    with pytest.raises(SystemExit, match="40-hex"):
        k.main()


def test_the_doc_states_the_scorers_bands():
    doc = " ".join(DOC.read_text().split())
    for t in (
        "[0.49, 0.57]",
        "[0.26, 0.36]",
        "at least 0.95",
        "at most 0.05",
        "at least 0.85",
        "4 to 12",
        "layer 12 or later",
        "all 8 random",
        "90%",
        "at least two layers",
        "2,000",
    ):
        assert t in doc, t
    assert f"{s.STEP100_BAND[0]}" in doc and f"{s.SHARE_BAND[1]}" in doc


def test_the_addendum_states_the_kernels_budget_and_the_new_rules():
    k = _kernel()
    text = DOC.read_text()
    add = " ".join(text[text.index("## Addendum, 2026-12-28") :].split())
    for t in (
        f"{k.SESSION_S:,} s (6.0 h)",
        f"Cap {k.CAPS_S['dry'] // 60} min",
        "8.2 + 6.0 = 14.2 of 15 h",
        "up to 129 layer sets (118 windows, 3 anchors, 8 random)",
        "above every shuffle's best AUC over all 25 positions",
        "shift_dropped",
        '"later" gives "mixed" whatever part 3 shows',
        "Part 1 has no reading",
    ):
        assert t in add, t
    assert abs(k.SESSION_S / 3600 - 6.0) < 0.05 and 8.2 + 6.0 <= 15
    n_windows = sum(len(g) for g in interp.windows(s.N_LAYERS))
    assert n_windows == 118 and n_windows + 3 + s.RANDOM_SETS == 129


def test_the_dry_part_runs_each_analysis_on_two_layers():
    k = _kernel()
    parts = k.dry_cmd("/m").split(" && ")
    assert len(parts) == 4
    cmds = [interp.parser().parse_args(p.split()[3:]) for p in parts]
    assert [c.cmd for c in cmds] == ["dry-inputs", "weights", "probe", "patch"]
    assert all(c.layers == 2 and c.model == "/m" for c in cmds)
    assert cmds[0].out == k.DRY and all(c.out == f"{k.OUT}/dry" for c in cmds[1:])
    assert all(c.trained == f"{k.DRY}/trained.pt" for c in cmds[1:])
    assert cmds[2].limit == 60 and cmds[2].device == "cuda:0"
    assert cmds[3].roll_device == "cuda:1" and cmds[3].eval_tokens == 16
    assert k.DRY.startswith("/tmp/") and k.CAPS_S["dry"] == 600


def test_ranks_by_hand():
    r = s._ranks(np.array([3.0, 1.0, 3.0, 2.0]))
    assert list(r) == [3.5, 1.0, 3.5, 2.0]


# ------------------------------------------- Verifier 2's mutants (PR 135)


@pytest.mark.parametrize(
    "shift,lo,hi,want",
    [
        (-2, -5, -1, "earlier"),  # exactly two layers counts (S1)
        (-1, -5, -1, "no shift"),
        (-3, -5, 0, "no shift"),  # the interval must be strictly below 0 (S2)
        (2, 1, 5, "later"),
        (3, 0, 5, "no shift"),  # strictly above 0 (S3)
        (1, 1, 5, "no shift"),
        (None, None, None, "not measured"),
        (-2, None, None, "not measured"),
    ],
)
def test_shift_reading_edges(shift, lo, hi, want):
    assert s.shift_reading(shift, lo, hi) == want


def test_beats_control_is_strict():
    assert s.beats_control(0.6, 0.59) is True
    assert s.beats_control(0.6, 0.6) is False  # S6
    assert s.beats_control(None, 0.5) is False


def test_control_best_takes_each_shuffles_best_position():
    control = [[0.50, 0.52, 0.49], [0.55, 0.51, 0.48], [0.47, 0.50, 0.57]]
    assert s.control_best(control) == 0.57


def test_no_signal_fails_item_4():
    flat = [0.0] * s.PROBE_LAYERS
    for seed in range(4):
        run = _run(sig_base=flat, sig_trained=flat)
        yb, yt = run["evals"][0]["correct"], run["evals"][1]["correct"]
        run["probe"] = _probe(yb, yt, flat, flat, seed=seed)
        out = s.score(run)
        assert out["part2"]["beats_control"] == {"base": False, "trained": False}
        assert out["items"]["4"] is False


def test_best_position_ties_go_to_the_earliest():
    assert s.best_position([0.5, 0.7, 0.6, 0.7]) == 1  # S5


def test_pct_by_hand():
    xs = [float(x) for x in range(1, 11)]
    assert s._pct(xs, 0.025) == 1.0 and s._pct(xs, 0.975) == 10.0  # S10
    big = [float(x) for x in range(2000)]
    assert s._pct(big, 0.025) == 50.0 and s._pct(big, 0.975) == 1950.0
    assert s._pct([None, float("nan")], 0.5) is None


def test_a_later_shift_is_mixed_whatever_part_3_shows():
    run = _run(sig_base=_curve(6, 3.0), sig_trained=_curve(18, 3.0))
    run["patch"] = [r for r in run["patch"] if r["kind"] != "base"]
    out = s.score(run)
    assert out["part2"]["reading"] == "later"
    assert out["part3"]["reading"] == "not measured"
    assert out["verdict"] == "mixed"


def test_an_earlier_shift_does_not_need_part_3():
    run = _run(sig_base=_curve(18, 3.0), sig_trained=_curve(6, 3.0))
    run["patch"] = [r for r in run["patch"] if r["kind"] != "base"]
    out = s.score(run)
    assert out["part3"]["reading"] == "not measured"
    assert out["verdict"] == "knows the answer earlier"  # S17


def test_no_shift_with_part_3_not_measured_is_not_measured():
    run = _run()
    run["patch"] = [r for r in run["patch"] if r["kind"] != "base"]
    assert s.score(run)["verdict"] == "not measured"


def test_exactly_half_reaches_half():
    out = s.score(_run(patch=_patch(rec=lambda ls: 0.5 if 12 in ls else 0.0)))
    assert out["part3"]["best_window_recovery"] == 0.5  # S8
    assert out["part3"]["width"] == 1 and out["part3"]["best_window"] == [12]


def test_item_10_needs_exactly_eight_random_sets():
    recs, pset, done = _patch()
    rnd = [i for i, r in enumerate(recs) if r["kind"] == "random"]
    del recs[rnd[-1]]
    out = s.score(_run(patch=(recs, pset, done)))
    assert len(out["part3"]["random_recoveries"]) == 7
    assert out["items"]["10"] is False  # S13


def test_the_bootstrap_is_paired_across_the_two_models():
    run = _run()
    base = {(r["labels"], r["layer"]): r for r in run["probe"] if r["model"] == "base"}
    run["probe"] = [r for r in run["probe"] if r["model"] == "base"] + [
        {**r, "model": "trained"} for r in base.values()
    ]
    run["evals"][1]["correct"] = run["evals"][0]["correct"]
    out = s.score(run)["part2"]
    assert all(p["diff_ci95"] == [0.0, 0.0] for p in out["layers"])  # S16
    assert out["shift"] == 0 and out["shift_ci95"] == [0, 0]


def test_a_layer_set_with_the_wrong_length_is_not_measured():
    recs, pset, done = _patch()
    recs[5] = {**recs[5], "correct": recs[5]["correct"][:-1]}
    out = s.score(_run(patch=(recs, pset, done)))
    assert out["part3"]["reading"] == "not measured"  # S21
    assert out["verdict"] == "not measured"


def test_a_missing_width_ends_the_search():
    recs, pset, done = _patch(rec=lambda ls: 0.26 * sum(1 for x in ls if x >= 12))
    recs = [r for r in recs if not (r["kind"] == "window" and len(r["layers"]) == 1)]
    out = s.score(_run(patch=(recs, pset, done)))
    assert out["part3"]["width"] is None  # S22: width 2 is not read past a gap
    assert out["part3"]["reading"] == "not measured"


def test_the_patch_set_must_be_the_runs_newly_solved_problems():
    run = _run()
    run["patch_set"] = {
        **run["patch_set"],
        "indices": run["patch_set"]["indices"][::-1],
    }
    out = s.score(run)
    assert out["part3"]["reading"] == "not measured" and out["items"]["6"] is False


def test_dropped_resamples_are_reported(monkeypatch):
    assert s.score(_run())["part2"]["shift_dropped"] == 0
    real_l90, calls = s.l90, []

    def l90(curve):
        # calls: the two point estimates, then (base, trained) per resample;
        # resamples 0, 3 and 7 lose base's L90, resample 5 loses trained's
        calls.append(1)
        k = len(calls) - 3
        if k >= 0 and (k // 2, k % 2) in {(0, 0), (3, 0), (7, 0), (5, 1)}:
            return None
        return real_l90(curve)

    monkeypatch.setattr(s, "l90", l90)
    out = s.score(_run())["part2"]
    assert len(calls) == 2 + 2 * s.BOOT
    assert out["shift_dropped"] == 4  # S28


def test_part3_without_indices_or_evals_is_not_measured():
    run = _run()
    run["patch_set"] = {"n": run["patch_set"]["n"]}
    run["evals"] = [{**e, "correct": None} for e in run["evals"]]
    out = s.score(run)
    assert (
        out["part3"]["reading"] == "not measured" and out["verdict"] == "not measured"
    )


def test_the_dry_part_counts_in_item_1():
    run = _run()
    run["dry_part"] = {"rc": 1}
    out = s.score(run)
    assert out["ran"]["dry part rc 0"] is False and out["items"]["1"] is False


def test_l90_counts_exactly_the_fraction(monkeypatch):
    monkeypatch.setattr(s, "L_FRACTION", 0.5)
    assert s.l90([0.5, 0.75, 1.0]) == 1  # 0.25 is exactly half of 0.5 (S4)
    assert s.l90([0.5, 0.5]) is None
