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
N = 80  # problems in the synthetic probe and evaluation lists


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
    rng = random.Random(1)
    yb = [int(rng.random() < 0.38) for _ in range(N)]
    yt = [int(v or rng.random() < 0.3) for v in yb]
    rel = share_rel or [0.010 + 0.0002 * i for i in range(24)]
    p_recs, p_set, p_done = patch or _patch()
    run = {
        "setup": {
            "sha": SHA,
            "sha_pinned": SHA,
            "dirty": "",
            "gpu": "Tesla T4",
            "gpus": "2",
        },
        "tests": {"ok": True, "rc": 0},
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
    assert out["part3"]["width"] == 6 and out["part3"]["best_window_start"] >= 12
    assert all(out["ran"].values())


@pytest.mark.parametrize(
    "acc,held", [(0.49, True), (0.4899, False), (0.57, True), (0.5701, False)]
)
def test_item_2_band_edges(acc, held):
    assert s.score(_run(acc100=acc))["items"]["2"] is held


def test_part1_share_and_reading():
    even = [0.01] * 24
    out = s.score(_run(share_rel=even))
    assert out["part1"]["share"] == pytest.approx(0.25)
    assert out["items"]["3"] is False and out["part1"]["reading"] == "spread"
    conc = [0.01] * 18 + [0.04] * 6  # top six hold 0.24 / 0.42
    out = s.score(_run(share_rel=conc))
    assert out["part1"]["share"] == pytest.approx(0.24 / 0.42)
    assert out["part1"]["reading"] == "concentrated" and out["items"]["3"] is False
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
        "patch_done": "interp/patch_done.json",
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
    assert k.SESSION_S <= 5.8 * 3600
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


def test_ranks_by_hand():
    r = s._ranks(np.array([3.0, 1.0, 3.0, 2.0]))
    assert list(r) == [3.5, 1.0, 3.5, 2.0]
