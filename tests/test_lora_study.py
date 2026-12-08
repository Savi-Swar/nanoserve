"""bench/lora_study.py: the rotation, and each condition on the tiny model
(the kernel conditions take the delta path, the others never do)."""

import argparse

from bench import lora_study as ls
from server.kernels import lora_delta
from server.lora import LoRABank, random_adapter
from tests.tiny import tiny_runner


def test_rotation_gives_every_condition_every_position():
    conds = ls.conditions(True)
    assert conds == ("base", "idle", "mixed", "hotswap", "mixed_k", "hotswap_k")
    assert ls.conditions(False) == ls.CONDITIONS
    orders = [ls.rotation(conds, r) for r in range(len(conds))]
    for pos in range(len(conds)):
        assert {o[pos] for o in orders} == set(conds)
    assert ls.rotation(conds, len(conds)) == conds
    assert ls.rotation(ls.CONDITIONS, 1) == ("idle", "mixed", "hotswap", "base")


def test_each_condition_runs_and_only_the_kernel_ones_take_the_delta_path():
    m = tiny_runner()
    a = argparse.Namespace(max_tokens=8, swap_every=2, adapters=3)
    spare = a.max_tokens // a.swap_every + 2
    bank = LoRABank(m.model, max_adapters=a.adapters + spare, max_rank=4, kernel=False)
    pool = [random_adapter(m.model, r=4, alpha=8.0, seed=k, std=0.3) for k in range(3)]
    for k in range(3):
        bank.load(f"a{k}", pool[k])
    bank.apply_pending()
    prompts = [m.encode(p) for p in ("hello there", "the quick brown fox", "a b c")]
    kernel_on = {}
    for cond in ls.conditions(True):
        before = lora_delta.KERNEL_CALLS + lora_delta.REFERENCE_CALLS
        tps, swaps = ls.run_once(m, bank, cond, prompts, a, pool)
        ran = lora_delta.KERNEL_CALLS + lora_delta.REFERENCE_CALLS - before
        assert tps > 0
        assert (ran > 0) == cond.endswith("_k"), cond
        assert (swaps > 0) == cond.startswith("hotswap"), cond
        # the original adapters are back for the next condition
        assert sorted(bank.names()) == ["a0", "a1", "a2"]
        kernel_on[cond] = bank.kernel
    assert kernel_on["mixed_k"] and not kernel_on["mixed"]


def test_each_kernel_condition_is_set_against_the_one_it_replaces():
    tps = {
        "base": [100.0, 101.0],
        "mixed": [80.0, 82.0],
        "mixed_k": [90.0, 92.0],  # apart from mixed
        "hotswap": [75.0, 79.0],
        "hotswap_k": [78.0, 80.0],  # overlaps hotswap
    }
    ab = ls.kernel_vs_matmul(tps)
    assert set(ab) == {"mixed_k", "hotswap_k"}
    assert ab["mixed_k"]["vs"] == "mixed" and not ab["mixed_k"]["within_noise"]
    assert abs(ab["mixed_k"]["change"] - (91.0 / 81.0 - 1.0)) < 1e-12
    assert ab["hotswap_k"]["vs"] == "hotswap" and ab["hotswap_k"]["within_noise"]
    assert ls.kernel_vs_matmul({"base": [1.0], "mixed": [1.0]}) == {}


def test_the_result_rows_carry_cost_and_the_kernel_comparison():
    tps = {
        "base": [100.0, 101.0],
        "idle": [99.0, 102.0],
        "mixed": [80.0, 82.0],
        "mixed_k": [90.0, 92.0],
    }
    launches = {c: {"kernel": 0, "reference": 0} for c in tps}
    launches["mixed_k"]["kernel"] = 7
    rows = ls.condition_rows(tps, launches)
    assert list(rows) == list(tps)
    assert rows["mixed_k"]["vs_matmul"] == ls.kernel_vs_matmul(tps)["mixed_k"]
    assert rows["mixed_k"]["delta_launches"] == {"kernel": 7, "reference": 0}
    assert "vs_matmul" not in rows["mixed"]
    assert rows["idle"]["within_noise"] and not rows["mixed"]["within_noise"]
    assert not rows["base"]["within_noise"] and rows["base"]["cost_vs_base"] == 0.0
    assert abs(rows["mixed"]["cost_vs_base"] - (1 - 81.0 / 100.5)) < 1e-12
