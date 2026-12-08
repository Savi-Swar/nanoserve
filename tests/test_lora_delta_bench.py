"""bench/lora_delta_bench.py: the parts that need no GPU (shapes, the
per-step sum, the verdict)."""

from types import SimpleNamespace

from bench import lora_delta_bench as lb


def test_shapes_of_the_adapted_projections():
    cfg = SimpleNamespace(
        hidden_size=1536,
        num_hidden_layers=28,
        num_attention_heads=12,
        num_key_value_heads=2,
    )
    shapes = lb.model_shapes(cfg)
    assert shapes == [
        {"N": 1536, "K": 1536, "projections": ["q_proj", "o_proj"], "calls": 56},
        {"N": 256, "K": 1536, "projections": ["k_proj", "v_proj"], "calls": 56},
    ]
    assert lb.model_shapes(cfg, targets=("v_proj",)) == [
        {"N": 256, "K": 1536, "projections": ["v_proj"], "calls": 28}
    ]


def test_step_ms_sums_calls_times_ms_for_one_batch():
    def row(M, calls, t, k):
        return {
            "M": M,
            "calls": calls,
            "graph": {"torch": {"mean": t}, "kernel": {"mean": k}},
        }

    rows = [row(8, 56, 0.10, 0.02), row(8, 56, 0.05, 0.01), row(32, 56, 1.0, 1.0)]
    assert abs(lb.step_ms(rows, 8, "torch", "graph") - 8.4) < 1e-9
    assert abs(lb.step_ms(rows, 8, "kernel", "graph") - 1.68) < 1e-9
    assert lb.step_ms(rows, 32, "torch", "graph") == 56.0


def test_verdict_needs_the_ranges_apart():
    assert lb.verdict({"min": 10, "max": 12}, {"min": 5, "max": 9}) == "kernel"
    assert lb.verdict({"min": 10, "max": 12}, {"min": 13, "max": 14}) == "torch"
    assert lb.verdict({"min": 10, "max": 12}, {"min": 9, "max": 10.5}) == "within noise"


def test_config_grid():
    grid = lb.configs()
    assert len(grid) == 24 and len({tuple(sorted(c.items())) for c in grid}) == 24
    assert all(c["block_k"] & (c["block_k"] - 1) == 0 for c in grid)
    assert lb.configs(quick=True) == [
        {"block_k": 256, "block_n": 256, "n_split": 0, "num_warps": 4}
    ]
