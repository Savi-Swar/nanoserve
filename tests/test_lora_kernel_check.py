"""bench/lora_kernel_check.py: the tie rule, and the two paths on the tiny
model (fp32: token-equal, and the delta path is the one that ran)."""

from bench import lora_kernel_check as kc
from server.lora import LoRABank, random_adapter
from tests.tiny import tiny_runner


def test_fp16_step_by_magnitude():
    assert kc.fp16_step(23.34) == 2**-6  # 16 to 32
    assert kc.fp16_step(-31.9) == 2**-6
    assert kc.fp16_step(32.0) == 2**-5
    assert kc.fp16_step(1.5) == 2**-10


def test_tie_needs_the_best_two_and_a_gap_within_two_steps():
    m = {"logits": {7: 23.359375, 9: 23.34375}, "top2": [7, 9], "top2_gap": 0.015625}
    assert kc.is_tie(m, 9, 7)
    assert kc.is_tie({**m, "top2_gap": 0.03125}, 7, 9)  # two steps
    assert not kc.is_tie({**m, "top2_gap": 0.05}, 7, 9)  # more than two
    assert not kc.is_tie({**m, "top2": [7, 4]}, 7, 9)  # not the best two


def test_cell_on_the_tiny_model_is_token_equal_and_ran_the_delta_path():
    m = tiny_runner()
    bank = LoRABank(m.model, max_adapters=4, max_rank=4, kernel=False)
    for k in range(3):
        bank.load(f"a{k}", random_adapter(m.model, r=4, alpha=8.0, seed=k, std=0.3))
    bank.apply_pending()
    m.lora = bank
    ids = [m.encode(p) for p in ("hello there", "the quick brown fox", "a b c")]
    c = kc.cell(m, bank, ids, ["a0", "a1", "a2"], 8)
    assert c["rows_equal"] == 3 and c["diffs"] == [] and c["passes"]
    assert c["reference_launches"] > 0 and c["kernel_launches"] == 0  # CPU
    assert not c["kernel_ran"] and not kc.gate([c])  # no kernel: no pass
    assert bank.kernel is False  # left as it was found


def test_a_row_that_differs_gets_a_margin(monkeypatch):
    m = tiny_runner()
    bank = LoRABank(m.model, max_adapters=4, max_rank=4, kernel=False)
    bank.load("a0", random_adapter(m.model, r=4, alpha=8.0, seed=0, std=0.3))
    bank.apply_pending()
    m.lora = bank
    ids = [m.encode("hello there")]
    real = kc.decode

    def fake(runner, bank, ids, names, n, kernel):
        toks = real(runner, bank, ids, names, n, kernel)
        if kernel:  # the kernel path "picks" another token at position 2
            toks[0][2] = (toks[0][2] + 1) % 50
        return toks

    monkeypatch.setattr(kc, "decode", fake)
    c = kc.cell(m, bank, ids, ["a0"], 6)
    assert c["rows_equal"] == 0 and not c["passes"]
    (d,) = c["diffs"]
    assert (d["row"], d["adapter"], d["at"]) == (0, "a0", 2)
    assert d["margin"]["top2"][0] == d["matmul"]  # the forward agrees with its own path
    assert set(d["margin"]["logits"]) == {d["kernel"], d["matmul"]}


def test_the_gate_needs_the_tie_rule_and_the_kernel_on_every_delta():
    ok = {"passes": True, "kernel_ran": True}
    assert kc.gate([ok, ok])
    assert not kc.gate([ok, {**ok, "passes": False}])
    assert not kc.gate([ok, {**ok, "kernel_ran": False}])
    assert not kc.gate([])


def test_kernel_ran_needs_a_kernel_launch_and_no_reference_launch(monkeypatch):
    """kernel_ran is computed from the launch counters across the kernel
    decode: both halves of it are pinned here by faking the counters."""
    from server.kernels import lora_delta

    m = tiny_runner()
    bank = LoRABank(m.model, max_adapters=4, max_rank=4, kernel=False)
    bank.load("a0", random_adapter(m.model, r=4, alpha=8.0, seed=0, std=0.3))
    bank.apply_pending()
    m.lora = bank
    ids = [m.encode("hello there")]

    def counted(kernel_calls, reference_calls):
        def fake(runner, bank, ids, names, n, kernel):
            if kernel:
                lora_delta.KERNEL_CALLS += kernel_calls
                lora_delta.REFERENCE_CALLS += reference_calls
            return [[1, 2, 3] for _ in ids]

        return fake

    for (k, r), ran in {(5, 0): True, (5, 1): False, (0, 0): False}.items():
        monkeypatch.setattr(kc, "decode", counted(k, r))
        c = kc.cell(m, bank, ids, ["a0"], 3)
        assert (c["kernel_launches"], c["reference_launches"]) == (k, r)
        assert c["kernel_ran"] is ran and c["passes"]


def test_the_result_file_passes_only_by_the_gate():
    ok = {"passes": True, "kernel_ran": True}
    refused = {"passes": True, "kernel_ran": False}
    assert kc.verdict([ok]) == {"cells": [ok], "passes": True}
    assert kc.verdict([ok, refused])["passes"] is False
