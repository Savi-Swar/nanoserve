"""RL session 1's scorer on synthetic sessions (bench/rl_s1_summary.py),
and the kernel, the doc and the scorer agreeing on the design."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from bench import rl_s1_summary as s

ROOT = Path(__file__).resolve().parents[1]


def _kernel():
    spec = importlib.util.spec_from_file_location(
        "kaggle_rl_s1", ROOT / "scripts" / "kaggle_rl_s1.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _bench(
    ns=3000.0,
    hf=1200.0,
    rounds=6,
    len_ns=200,
    len_hf=205,
    acc=(0.35, 0.36),
    jitter=0.01,
):
    recs = []
    for r in range(rounds):
        for pos, arm in enumerate(s.ORDER):
            fast = arm == "nanoserve"
            recs.append(
                {
                    "round": r,
                    "pos": pos,
                    "arm": arm,
                    "tok_per_s": (ns if fast else hf) * (1 + jitter * pos),
                    "completion_tokens": 512 * (len_ns if fast else len_hf),
                    "rows": 512,
                    "accuracy": acc[0] if fast else acc[1],
                }
            )
    return recs


def _steps(ns_step=80.0, hf_step=120.0, ns_roll=30.0, hf_roll=70.0, sync=0.4, n=24):
    out = []
    for i in range(n):
        arm = ("main", "hf", "hf", "main")[(i // 3) % 4]
        fast = arm == "main"
        out.append(
            {
                "step": i,
                "step_s": ns_step if fast else hf_step,
                "rollout_s": ns_roll if fast else hf_roll,
                "train_s": 49.0,
                "sync_s": sync,
                "rows_trained": 500,
                "reward_mean": 0.35,
                "completion_len_mean": 200,
                "extra": {"backend": arm, "sync_other_s": sync},
            }
        )
    return out


def _calib(rewards: dict[str, float], lens=None):
    runs = {}
    for lr, r in rewards.items():
        ln = (lens or {}).get(lr, 200)
        runs[lr] = [
            {
                "step": i,
                "reward_mean": r * min(1.0, (i + 1) / 20),
                "completion_len_mean": ln,
            }
            for i in range(30)
        ]
    return runs


def _session(**kw):
    base = [
        {
            "step": 0,
            "set": "gsm8k",
            "accuracy": 0.36,
            "ci95": [0.33, 0.39],
            "n": 1319,
            "mean_len": 170,
            "boxed_rate": 0.1,
        },
        {
            "step": 0,
            "set": "math500",
            "accuracy": 0.12,
            "ci95": [0.09, 0.15],
            "n": 500,
            "mean_len": 250,
            "boxed_rate": 0.2,
        },
    ]
    ok = {"rc": 0}
    return {
        "base": kw.get("base", base),
        "bench": kw.get("bench", _bench()),
        "inloop": kw.get("inloop", _steps()),
        "calib": kw.get("calib", _calib({"1e-6": 0.40, "3e-6": 0.45, "1e-5": 0.50})),
        "results": kw.get(
            "results",
            {
                "tests": {"rc": 0, "ok": True},
                "base": ok,
                "bench": ok,
                "inloop": ok,
                "calib": {"runs": {lr: {"rc": 0} for lr in s.CALIB_LRS}},
            },
        ),
    }


def test_a_session_that_holds_every_item():
    out = s.score(_session())
    assert out["verdict"] == "nanoserve speeds up the loop"
    assert out["items"] == {str(i): True for i in range(1, 8)}
    assert out["bench"]["ratio_median"] == pytest.approx(2.5, rel=0.02)
    assert out["inloop"]["step_ratio"] == pytest.approx(1.5)
    assert out["inloop"]["gpu_hours_per_step"]["nanoserve"] == pytest.approx(
        2 * 80 / 3600
    )
    assert out["calib"]["pick"] == "1e-5"


def test_overlapping_batches_fail_the_primary_item():
    bench = _bench(ns=1900, hf=1200)
    bench[0]["tok_per_s"] = 1100  # one nanoserve batch slower than the HF batches
    out = s.score(_session(bench=bench))
    assert not out["items"]["3"] and out["verdict"] == "no speedup"


def test_the_gain_must_hold_in_each_order():
    bench = _bench()
    for r in bench:
        if r["pos"] == 3:
            r["tok_per_s"] = 1500.0  # pos 3 / pos 2 is 1.24 < 1.5
    out = s.score(_session(bench=bench))
    assert out["bench"]["order_medians"][1] < 1.5 and not out["items"]["3"]


def test_a_faster_rollout_without_a_faster_loop():
    out = s.score(_session(inloop=_steps(ns_step=100, hf_step=110)))
    assert out["items"]["3"] and not out["items"]["5"]
    assert out["verdict"] == "faster rollouts, not a faster loop"


def test_shorter_outputs_or_another_accuracy_fail_item_4():
    assert not s.score(_session(bench=_bench(len_hf=240)))["items"]["4"]
    assert not s.score(_session(bench=_bench(acc=(0.35, 0.42))))["items"]["4"]


def test_a_slow_sync_fails_item_6():
    assert not s.score(_session(inloop=_steps(sync=2.5)))["items"]["6"]
    # 5% of an 80 s step is 4 s; 3 s passes the share but not 2 s
    assert not s.score(_session(inloop=_steps(sync=3.0)))["items"]["6"]
    assert s.score(_session(inloop=_steps(sync=1.9)))["items"]["6"]


def test_step_zero_is_left_out_and_the_schedule_is_checked():
    steps = _steps()
    steps[0]["step_s"] = 900.0  # a slow first step does not move the ratio
    assert s.score(_session(inloop=steps))["inloop"]["step_ratio"] == pytest.approx(1.5)
    steps[4]["extra"]["backend"] = "main"  # step 4 belongs to an HF block
    out = s.score(_session(inloop=steps))
    assert out["inloop"]["schedule_ok"] is False and not out["items"]["5"]


def test_base_bands_and_counts():
    out = s.score(_session())
    assert out["items"]["1"] and out["items"]["2"]
    base = _session()["base"]
    base[0]["accuracy"] = 0.43
    assert not s.score(_session(base=base))["items"]["1"]
    base = _session()["base"]
    base[0]["n"] = 1000  # a partial evaluation is not the test set
    assert not s.score(_session(base=base))["items"]["1"]


def test_item_7_needs_every_record_and_every_rc():
    assert not s.score(_session(bench=_bench()[:-1]))["items"]["7"]
    res = _session()["results"]
    res["calib"]["runs"]["1e-5"]["rc"] = 124
    assert not s.score(_session(results=res))["items"]["7"]


# --- the calibration rule --------------------------------------------------


def test_the_highest_reward_wins_unless_within_the_tie_of_a_lower_rate():
    assert (
        s.calib_pick(_calib({"1e-6": 0.40, "3e-6": 0.45, "1e-5": 0.455}))["pick"]
        == "3e-6"
    )
    assert (
        s.calib_pick(_calib({"1e-6": 0.40, "3e-6": 0.405, "1e-5": 0.30}))["pick"]
        == "1e-6"
    )


def test_a_collapsed_rate_is_never_picked():
    # short completions
    runs = _calib({"1e-6": 0.40, "3e-6": 0.45, "1e-5": 0.60}, lens={"1e-5": 12})
    assert s.calib_pick(runs)["pick"] == "3e-6"
    # reward fell below half its best 5-step mean
    runs = _calib({"1e-6": 0.40, "3e-6": 0.45, "1e-5": 0.60})
    for r in runs["1e-5"][:15]:
        r["reward_mean"] = 1.3  # best 5-step mean 1.3; the window's 0.6 < 0.65
    assert s.calib_pick(runs)["runs"]["1e-5"]["collapsed"]


def test_all_collapsed_falls_back_and_a_short_run_counts_as_collapsed():
    runs = _calib(
        {"1e-6": 0.4, "3e-6": 0.4, "1e-5": 0.4}, lens={lr: 5 for lr in s.CALIB_LRS}
    )
    out = s.calib_pick(runs)
    assert out["pick"] == "1e-6" and out["fallback"]
    runs = _calib({"1e-6": 0.40, "3e-6": 0.45, "1e-5": 0.60})
    runs["1e-5"] = runs["1e-5"][:25]
    assert s.calib_pick(runs)["pick"] == "3e-6"


# --- files, kernel and doc agree --------------------------------------------


def test_load_dir_reads_the_download_layout(tmp_path):
    d = _session()
    out = tmp_path / "out"
    for sub, recs in (
        ("base", d["base"]),
        ("bench", d["bench"]),
        ("inloop", d["inloop"]),
    ):
        (out / sub).mkdir(parents=True)
        name = {"base": "evals", "bench": "bench", "inloop": "steps"}[sub]
        (out / sub / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in recs)
        )
    for lr, recs in d["calib"].items():
        (out / f"calib_{lr}").mkdir()
        (out / f"calib_{lr}" / "steps.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in recs)
        )
    for k, v in d["results"].items():
        (out / f"{k}.result.json").write_text(json.dumps(v))
    got = s.score(s.load_dir(str(tmp_path)))
    assert got["verdict"] == "nanoserve speeds up the loop" and got["items_held"] == 7


def test_the_kernel_runs_the_design_the_scorer_scores():
    k = _kernel()
    assert (k.ROUNDS, k.INLOOP_STEPS, k.BLOCK) == (s.ROUNDS, s.INLOOP_STEPS, s.BLOCK)
    assert k.CALIB_LRS == s.CALIB_LRS and k.CALIB_STEPS == max(s.CALIB_WINDOW) + 1
    assert k.MODEL_ID == "Qwen/Qwen2.5-0.5B"
    assert k.REVISION == "060db6499f32faf8b98477b0a26969ef7d8b9987"
    assert "--prompts 64 --group 8 --max-tokens 512 --temperature 1.0" in k.COMMON
    assert "--hf-batch 512" in k.COMMON
    assert k.WARM_S == 300
    # 5.6 session hours at most
    assert k.HARD_S - 60 == k.SESSION_S <= 5.6 * 3600
    assert "tests/test_rl_s1_t4.py" in k.TESTS


def test_the_doc_states_the_scorers_bands():
    doc = " ".join((ROOT / "docs" / "rl_s1_t4.md").read_text().split())
    for t in (
        "is within [0.30, 0.42]",
        "is within [0.05, 0.22]",
        "is at least 1.5 (band [1.5, 6.0])",
        "within [0.90, 1.10] of nanoserve's",
        "differ by at most 0.05",
        "is within [1.2, 3.0]",
        "is at least 1.5.",
        "is at most 2.0 s",
        "at most 5% of the median nanoserve step time",
        "(24 bench records, 24 steps)",
        "learning rates 1e-6, 3e-6 and 1e-5",
        "mean training reward over steps 20-29",
        "below 30 tokens",
        "within 0.01 of a lower rate's reward",
        "session 2 uses 1e-6",
        "at most 5.6 session hours",
    ):
        assert t in doc, t
    assert (s.BASE_GSM8K_BAND, s.BASE_MATH_BAND) == ((0.30, 0.42), (0.05, 0.22))
    assert (s.SPEED_MIN, s.SPEED_BAND, s.LEN_BAND, s.ACC_GAP_MAX) == (
        1.5,
        (1.5, 6.0),
        (0.9, 1.1),
        0.05,
    )
    assert (s.STEP_BAND, s.ROLLOUT_MIN, s.SYNC_MAX_S, s.SYNC_SHARE_MAX) == (
        (1.2, 3.0),
        1.5,
        2.0,
        0.05,
    )
    assert (s.COLLAPSE_LEN, s.CALIB_TIE, s.CALIB_FALLBACK) == (30, 0.01, "1e-6")


# --- addendum 2026-12-24 and the edges Verifier 2's mutants found -----------


def _set(bench, pos, value, rounds=None):
    for r in bench:
        if r["pos"] == pos and (rounds is None or r["round"] in rounds):
            r["tok_per_s"] = value
    return bench


def test_a_median_of_exactly_1_5_and_exactly_6_0_holds_and_above_6_0_is_out_of_band():
    out = s.score(_session(bench=_bench(ns=3000, hf=2000, jitter=0)))
    assert out["bench"]["ratio_median"] == 1.5 and out["items"]["3"]
    out = s.score(_session(bench=_bench(ns=6000, hf=1000, jitter=0)))
    assert out["bench"]["ratio_median"] == 6.0 and out["items"]["3"]
    out = s.score(_session(bench=_bench(ns=7500, hf=1000, jitter=0)))
    assert not out["items"]["3"] and out["verdict"] == "out of band"


def test_a_nanoserve_batch_equal_to_the_fastest_hf_batch_overlaps():
    bench = _set(_bench(ns=3000, hf=1200, jitter=0), 0, 1200.0, rounds={0})
    out = s.score(_session(bench=bench))
    assert (
        out["bench"]["ratio_median"] >= 1.5
        and min(out["bench"]["order_medians"]) >= 1.5
    )
    assert not out["items"]["3"]


def test_the_first_order_alone_can_fail_item_3():
    bench = _set(_set(_bench(ns=3000, hf=1200, jitter=0), 0, 1500.0), 3, 4500.0)
    out = s.score(_session(bench=bench))
    assert out["bench"]["order_medians"] == [1.25, 3.75] and not out["items"]["3"]


def test_the_second_order_pairs_position_3_with_position_2():
    bench = _set(
        _set(_set(_bench(ns=3000, hf=1200, jitter=0), 2, 2400.0), 0, 4000.0), 3, 3000.0
    )
    out = s.score(_session(bench=bench))
    assert out["bench"]["order_medians"][1] == 1.25 and not out["items"]["3"]


def test_five_rounds_are_not_measured():
    out = s.score(_session(bench=_bench(rounds=5)))
    assert not out["items"]["3"] and out["verdict"] == "not measured"


def test_an_accuracy_gap_equal_to_the_bound_holds(monkeypatch):
    """No pair of float accuracies pools to exactly 0.05, so the bound is set
    to the pooled gap itself: the comparison is <=."""
    out = s.score(_session(bench=_bench(acc=(0.30, 0.35))))
    gap = out["bench"]["accuracy"]["hf"] - out["bench"]["accuracy"]["nanoserve"]
    monkeypatch.setattr(s, "ACC_GAP_MAX", gap)
    assert s.score(_session(bench=_bench(acc=(0.30, 0.35))))["items"]["4"]
    monkeypatch.setattr(s, "ACC_GAP_MAX", gap * (1 - 1e-9))
    assert not s.score(_session(bench=_bench(acc=(0.30, 0.35))))["items"]["4"]


def test_the_rollout_phase_clause_of_item_5():
    out = s.score(_session(inloop=_steps(ns_roll=30.0, hf_roll=40.0)))
    assert out["inloop"]["step_ratio"] == 1.5 and not out["items"]["5"]


def test_the_sync_median_counts_only_steps_that_trained():
    steps = _steps(sync=0.4)
    for r in steps[:13]:
        r["rows_trained"], r["sync_s"] = 0, 3.0
    assert s.score(_session(inloop=steps))["items"]["6"]


def test_the_sync_share_uses_the_median_nanoserve_step():
    steps = _steps(ns_step=30.0, hf_step=45.0, ns_roll=10.0, hf_roll=25.0, sync=1.4)
    next(r for r in steps if r["extra"]["backend"] == "main" and r["step"] > 0)[
        "step_s"
    ] = 1.0
    out = s.score(_session(inloop=steps))
    assert out["inloop"]["sync_share"] == 1.4 / 30.0 and out["items"]["6"]
    out = s.score(
        _session(
            inloop=_steps(
                ns_step=30.0, hf_step=45.0, ns_roll=10.0, hf_roll=25.0, sync=1.9
            )
        )
    )
    assert out["inloop"]["sync_s_median"] <= 2.0 and not out["items"]["6"]


def test_an_inloop_run_cut_short_scores_false_without_crashing():
    out = s.score(_session(inloop=_steps(n=3)))
    assert not out["items"]["5"] and not out["items"]["6"]
    assert out["verdict"] == "faster rollouts; the loop not measured"
    out = s.score(_session(inloop=_steps(n=10)))
    assert (
        not out["items"]["5"]
        and out["verdict"] == "faster rollouts; the loop not measured"
    )


def test_near_ties_chain_down_to_the_lowest_rate():
    assert (
        s.calib_pick(_calib({"1e-6": 0.300, "3e-6": 0.305, "1e-5": 0.312}))["pick"]
        == "1e-6"
    )
    # 1e-5 clears both lower rates by more than the tie
    assert (
        s.calib_pick(_calib({"1e-6": 0.300, "3e-6": 0.305, "1e-5": 0.320}))["pick"]
        == "1e-5"
    )
    # a collapsed lower rate takes no part: 3e-6 is within the tie of the
    # collapsed 1e-6 and still eligible; 1e-5 stays within the tie of 3e-6
    runs = _calib({"1e-6": 0.300, "3e-6": 0.305, "1e-5": 0.312}, lens={"1e-6": 10})
    assert s.calib_pick(runs)["pick"] == "3e-6"


def test_a_length_of_exactly_30_tokens_has_not_collapsed():
    runs = _calib({"1e-6": 0.40, "3e-6": 0.45, "1e-5": 0.60}, lens={"1e-5": 30})
    assert s.calib_pick(runs)["pick"] == "1e-5"


def test_the_window_is_steps_20_to_29():
    runs = _calib({"1e-6": 0.40, "3e-6": 0.0, "1e-5": 0.405}, lens={"3e-6": 5})
    for r in runs["1e-5"]:
        r["reward_mean"] = 0.6 if 15 <= r["step"] < 20 else 0.405
    for r in runs["1e-6"]:
        r["reward_mean"] = 0.40
    assert s.calib_pick(runs)["pick"] == "1e-6"


def test_the_length_ratio_is_hf_over_nanoserve():
    out = s.score(_session(bench=_bench(len_ns=200, len_hf=181)))
    assert out["bench"]["len_ratio"] == 0.905 and out["items"]["4"]
    out = s.score(_session(bench=_bench(len_ns=181, len_hf=200)))
    assert not out["items"]["4"]  # 1.105


def test_a_rate_must_clear_every_lower_rate_not_just_the_next():
    # 1e-5 clears 3e-6 but is within the tie of 1e-6
    runs = _calib({"1e-6": 0.310, "3e-6": 0.200, "1e-5": 0.315})
    assert s.calib_pick(runs)["pick"] == "1e-6"


def test_only_step_0_evaluations_are_the_base_model():
    base = _session()["base"] + [
        {
            "step": 50,
            "set": "gsm8k",
            "accuracy": 0.9,
            "ci95": [0.88, 0.92],
            "n": 1319,
            "mean_len": 1,
            "boxed_rate": 1,
        }
    ]
    out = s.score(_session(base=base))
    assert out["base"]["gsm8k"]["accuracy"] == 0.36 and out["items"]["1"]


def test_the_addendum_states_the_rules_the_scorer_now_applies():
    doc = " ".join((ROOT / "docs" / "rl_s1_t4.md").read_text().split())
    add = doc[doc.index("## Addendum (2026-12-24, before any run") :]
    for t in (
        "Item 3 needs the median R within [1.5, 6.0], not only at least 1.5.",
        'the verdict is "out of band"',
        "items 5 and 6 are False",
        "within 0.01 of the reward of *any* lower rate that did not collapse",
        "0.300, 0.305 and 0.312 pick 1e-6",
        "Collapsed rates take no part in the comparison.",
        "counts as collapsed",
        "the order 1e-6, 3e-6, 1e-5",
        '"not measured", never "no speedup"',
        '"faster rollouts; the loop not measured"',
        "the importance ratio is exactly 1 and the clip never engages",
        "about 12-12.5, of a T4's ~15",
    ):
        assert t in add, t
    assert (
        s.calib_pick(_calib({"1e-6": 0.300, "3e-6": 0.305, "1e-5": 0.312}))["pick"]
        == "1e-6"
    )
    k = _kernel()
    assert k.CALIB_LRS == ("1e-6", "3e-6", "1e-5")  # the highest rate runs last


def test_the_verdict_at_exactly_the_band_edges():
    for ns, hf in ((3000, 2000), (6000, 1000)):
        out = s.score(_session(bench=_bench(ns=ns, hf=hf, jitter=0)))
        assert out["verdict"] == "nanoserve speeds up the loop", (ns, hf)


def test_a_failed_part_with_its_records_present_fails_item_7():
    for part in ("base", "bench", "inloop"):
        res = _session()["results"]
        res[part] = {"rc": 1}  # e.g. an out-of-memory error after the records
        out = s.score(_session(results=res))
        assert not out["items"]["7"], part
        assert out["items"]["1"] and out["items"]["3"]  # the records still score


def test_an_off_schedule_inloop_is_the_loop_not_measured():
    steps = _steps()
    steps[4]["extra"]["backend"] = "main"
    out = s.score(_session(inloop=steps))
    assert (
        len(steps) == 24 and out["verdict"] == "faster rollouts; the loop not measured"
    )


def test_gpu_memory_is_reported_per_arm_and_scores_nothing():
    bench = _bench()
    for r in bench:
        r["mem"] = {"max_reserved_gb": 11.5 if r["arm"] == "hf" else 7.25}
    out = s.score(_session(bench=bench))
    assert out["bench"]["max_reserved_gb"] == {"nanoserve": 7.25, "hf": 11.5}
    assert out["items"] == s.score(_session())["items"]


def test_the_bench_reads_gpu_memory_in_gb(monkeypatch):
    import torch

    from rl import run

    assert run._gpu_mem("cpu") == {}
    g = 1 << 30
    for name, v in (
        ("memory_allocated", 3 * g),
        ("memory_reserved", 4 * g),
        ("max_memory_allocated", 5 * g),
        ("max_memory_reserved", 6 * g),
    ):
        monkeypatch.setattr(torch.cuda, name, lambda d, v=v: v)
    assert run._gpu_mem("cuda:1") == {
        "allocated_gb": 3.0,
        "reserved_gb": 4.0,
        "max_allocated_gb": 5.0,
        "max_reserved_gb": 6.0,
    }


def test_the_addendum_note_separates_readings_from_changes():
    doc = " ".join((ROOT / "docs" / "rl_s1_t4.md").read_text().split())
    note = doc[doc.index("### Note on the addendum (2026-12-24, before any run)") :]
    for t in (
        "Two of the rules above are readings of the frozen text:",
        "The rest are changes made before the run, not readings:",
        'rule 1\'s "out of band" verdict;',
        "rule 3's gap-fills (collapsed rates take no part; an incomplete run counts as collapsed);",
        'rule 4\'s verdicts ("not measured"; "the loop not measured").',
        "puts the decode peak near 12.6 GB",
        "The scorer reports each arm's highest reserved peak without scoring it.",
    ):
        assert t in note, t
