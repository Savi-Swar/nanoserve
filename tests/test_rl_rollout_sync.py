"""Rollouts and weight sync on the tiny model (rl/rollout.py, rl/sync.py).

- **Sync:** after a sync the engine computes the trainer's logits, merged or
  not, with every engine tensor still at its old address.
- **Rollouts:** nanoserve's greedy rollout equals Hugging Face generate's,
  before and after a sync. The stop cut and EOS handling are the same on
  both backends.
"""

from __future__ import annotations

import copy

import pytest
import torch

from rl import rollout, sync
from server.request import SamplingParams
from tests.tiny import EOS, tiny_runner


def _perturbed_policy(runner, seed=1, scale=0.05):
    """A trainer copy of the engine's model with every weight moved."""
    policy = copy.deepcopy(runner.model).train()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in policy.parameters():
            p.add_(torch.randn(p.shape, generator=g) * scale)
    return policy


def _logits(model, ids):
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids])).logits[0]


IDS = list(b"Question: 2+2?\nAnswer:")


@pytest.mark.parametrize("merge", [False, True])
def test_after_a_sync_the_engine_computes_the_trainers_logits(merge):
    from server.decode_gemm import is_merged, merge_projections

    r = tiny_runner()
    policy = _perturbed_policy(r)
    if merge:
        assert merge_projections(r.model) > 0 and is_merged(r.model)
    before = {k: v.data_ptr() for k, v in r.model.state_dict().items()}
    assert not torch.allclose(_logits(r.model, IDS), _logits(policy, IDS))
    ws = sync.WeightSync(policy, r)
    nbytes = ws.sync()
    assert torch.allclose(_logits(r.model, IDS), _logits(policy, IDS), atol=1e-5)
    # every tensor the engine holds is where it was: graphs stay valid
    assert {k: v.data_ptr() for k, v in r.model.state_dict().items()} == before
    # each trainer parameter once (the tied head shares the embedding)
    assert nbytes == sum(p.numel() * 4 for p in policy.parameters())
    # a second step's weights land too
    with torch.no_grad():
        for p in policy.parameters():
            p.mul_(0.9)
    ws.sync()
    assert torch.allclose(_logits(r.model, IDS), _logits(policy, IDS), atol=1e-5)
    assert ws.syncs == 2


def test_merged_names_resolve_into_the_merged_weight():
    from server.decode_gemm import merge_projections

    r = tiny_runner()
    merge_projections(r.model)
    attn = r.model.model.layers[0].self_attn
    k = sync._resolve(r.model, "model.layers.0.self_attn.k_proj.weight")
    q_rows = attn.qkv_proj.weight.shape[0] - 2 * k.shape[0]
    assert k.data_ptr() == attn.qkv_proj.weight[q_rows:].data_ptr()
    with pytest.raises(KeyError):
        sync._resolve(r.model, "model.layers.0.self_attn.nope.weight")


def test_shape_mismatch_and_unsupported_engines_are_refused():
    r = tiny_runner()
    other = tiny_runner(layers=1).model
    other.model.embed_tokens = torch.nn.Embedding(300, 64)
    with pytest.raises(ValueError):
        sync.plan(other, r.model)
    r.quant = "int8"
    with pytest.raises(ValueError, match="quantized"):
        sync.WeightSync(r.model, r)
    r.quant = None

    class State:
        prefix_cache = True

    with pytest.raises(ValueError, match="prefix cache"):
        sync.WeightSync(r.model, r, State())


# --- rollouts ---------------------------------------------------------------

GREEDY = SamplingParams(max_tokens=24, temperature=0.0)
PROMPTS = [list(b"Question: 1+1?\nAnswer:"), list(b"Question: 3*4?\nAnswer:")]


def _hf(policy, runner, batch=64):
    return rollout.HFRollout(policy, runner.tokenizer, batch=batch, stops=())


def test_nanoserve_greedy_rollouts_equal_hf_generate_before_and_after_a_sync():
    r = tiny_runner()
    ns = rollout.NanoserveRollout(r, num_blocks=64, block_size=4, stops=())
    out_ns, st = ns.generate(PROMPTS, 3, GREEDY)
    out_hf, _ = _hf(r.model, r).generate(PROMPTS, 3, GREEDY)
    assert out_ns == out_hf
    assert len(out_ns) == 6 and out_ns[0] == out_ns[1] == out_ns[2]
    assert st.completion_tokens == sum(len(c) for c in out_ns) and st.steps > 0
    # move the weights, sync, roll out again from the same running state
    policy = _perturbed_policy(r, scale=0.3)
    sync.WeightSync(policy, r, ns.state).sync()
    after_ns, _ = ns.generate(PROMPTS, 3, GREEDY)
    after_hf, _ = _hf(policy, r).generate(PROMPTS, 3, GREEDY)
    assert after_ns == after_hf and after_ns != out_ns


def test_a_small_pool_refills_as_rows_finish():
    r = tiny_runner()
    # each sequence reserves prompt (22) + 24 tokens = 12 blocks of 4; 30
    # blocks hold two at a time
    ns = rollout.NanoserveRollout(r, num_blocks=30, block_size=4, stops=())
    out, _ = ns.generate(PROMPTS, 4, GREEDY)
    full, _ = rollout.NanoserveRollout(
        r, num_blocks=256, block_size=4, stops=()
    ).generate(PROMPTS, 4, GREEDY)
    assert out == full


def test_sampled_rollouts_vary_within_a_group():
    torch.manual_seed(0)
    r = tiny_runner()
    ns = rollout.NanoserveRollout(r, num_blocks=128, block_size=4, stops=())
    out, _ = ns.generate(PROMPTS[:1], 8, SamplingParams(max_tokens=16, temperature=1.0))
    assert len({tuple(c) for c in out}) > 1


class _Tok:
    """Byte decoding with EOS as no text."""

    def decode(self, ids):
        return bytes(i for i in ids if i < 256).decode("utf-8", "replace")


def test_cut_at_stop_drops_the_stop_text_and_keeps_eos():
    dec = _Tok().decode
    toks = list(b"x = 4. \\boxed{4}\nQuestion: next")
    cut = rollout.cut_at_stop(toks, dec, EOS)
    assert dec(cut) == "x = 4. \\boxed{4}"
    toks = list(b"\\boxed{4}") + [EOS] + list(b"junk")
    assert rollout.cut_at_stop(toks, dec, EOS) == list(b"\\boxed{4}") + [EOS]
    assert rollout.cut_at_stop(list(b"no stop"), dec, EOS) == list(b"no stop")


def test_nanoserve_evicts_a_row_once_it_writes_a_stop():
    r = tiny_runner()
    ns = rollout.NanoserveRollout(r, num_blocks=64, block_size=4, stops=())
    free, _ = ns.generate(PROMPTS[:1], 1, GREEDY)
    # stop on the text its first 6 greedy tokens write: the row is cut there
    stop = bytes(t for t in free[0][2:6] if t < 256).decode("utf-8", "replace")
    if not stop or "\ufffd" in stop:
        pytest.skip("the tiny model's greedy bytes are not printable")
    ns2 = rollout.NanoserveRollout(
        r, num_blocks=64, block_size=4, stops=(stop,), stop_every=2
    )
    out, st = ns2.generate(PROMPTS[:1], 1, GREEDY)
    assert stop not in ns2.decode(out[0])
    assert st.generated_tokens < len(free[0]) and len(out[0]) <= 2 + len(stop)
