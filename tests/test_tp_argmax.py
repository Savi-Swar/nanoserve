"""The local argmax on the vocabulary-split head (server/tp_argmax.py).

Single process: each rank's (value, index) pair, picked across ranks, is
torch.argmax over the joined row, including ties across ranks (the lowest
global index wins), NaNs, all -inf rows and the zero rows padding the last
rank. Two gloo processes: the gathered argmax on random split logits, and
the tiny model served greedy with the switch on gives the unsharded tokens,
while a batch with a sampled row falls back to the full gather."""

from __future__ import annotations

import os
import pathlib
import socket

import pytest
import torch
import torch.multiprocessing as mp

from server import tp_argmax as ta
from tests.test_tensor_parallel import LATE, PROMPTS, _drive
from tests.tiny import tiny_runner


def _shards(full: torch.Tensor, world: int) -> list[torch.Tensor]:
    """full [rows, V] split as VocabParallelHead splits its rows: n per rank,
    the last padded with zero logits (zero weight rows, no bias)."""
    V = full.shape[-1]
    n = -(-V // world)
    pad = torch.cat([full, full.new_zeros(full.shape[0], world * n - V)], -1)
    return list(pad.split(n, dim=-1))


def _local_pick(full: torch.Tensor, world: int) -> torch.Tensor:
    V = full.shape[-1]
    parts = _shards(full, world)
    pairs = [ta.local_max(y, r, y.shape[-1], V) for r, y in enumerate(parts)]
    vals = torch.stack([v.float() for v, _ in pairs])
    idx = torch.stack([i for _, i in pairs])
    return ta.pick(vals, idx)


@pytest.mark.parametrize("world", [2, 3, 4])
@pytest.mark.parametrize("V", [8, 7, 258, 1001])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_random_rows_match_torch_argmax(world, V, dtype):
    g = torch.Generator().manual_seed(V * 10 + world)
    full = torch.randn(64, V, generator=g).to(dtype)
    # coarse values make ties common, within and across ranks
    coarse = (torch.randint(0, 4, (64, V), generator=g) - 6).to(dtype)
    for x in (full, coarse):
        assert torch.equal(_local_pick(x, world), x.argmax(-1))


def test_a_tie_across_ranks_goes_to_the_lowest_index():
    V, world = 10, 2  # rank 0 holds 0..4, rank 1 holds 5..9
    x = torch.full((4, V), -1.0)
    x[0, [3, 7]] = 2.0  # rank 0 first
    x[1, [5, 9]] = 2.0  # both on rank 1
    x[2, [4, 5]] = 2.0  # the two sides of the boundary
    x[3, [0, 9]] = 2.0  # the ends
    got = _local_pick(x, world)
    assert got.tolist() == [3, 5, 4, 0] == x.argmax(-1).tolist()
    # three ranks, the maximum on ranks 1 and 2 only
    y = torch.full((1, 9), 0.0)
    y[0, [4, 8]] = 1.0
    assert _local_pick(y, 3).tolist() == [4] == y.argmax(-1).tolist()


def test_the_padding_never_wins():
    # V odd: the last rank's padded column holds a zero logit, above every
    # real (negative) logit, and must be ignored
    x = -torch.rand(5, 7) - 1.0
    parts = _shards(x, 2)
    assert parts[1].shape[-1] == 4 and torch.all(parts[1][:, -1] == 0)
    assert torch.equal(_local_pick(x, 2), x.argmax(-1))
    # a rank holding only padding (V=5 at world 4: n=2, rank 3 has none)
    y = -torch.rand(3, 5) - 1.0
    assert torch.equal(_local_pick(y, 4), y.argmax(-1))


def test_nans_and_minus_inf_rows_match_torch_argmax():
    nan, inf = float("nan"), float("inf")
    x = torch.zeros(5, 8)
    x[0, 6] = nan  # a NaN on rank 1 only beats rank 0's numbers
    x[1, [2, 5]] = nan  # NaNs on both ranks: the first
    x[2] = -inf  # all -inf: index 0
    x[3, 1], x[3, 6] = inf, inf  # +inf tie across ranks
    x[4, 7] = nan
    x[4, 0] = inf
    assert torch.equal(_local_pick(x, 2), x.argmax(-1))


def test_the_switch(monkeypatch):
    """Unset or empty: on at two ranks (the measured size,
    docs/tp_argmax_alt_t4.md), off at any other; 0 turns it off and 1 on at
    any size."""
    assert ta.DEFAULT_WORLDS == (2,)
    for v, world, want in [
        (None, 2, True), ("", 2, True), ("  ", 2, True),
        (None, 4, False), ("", 3, False), (None, 8, False),
        ("1", 2, True), ("ON", 4, True), ("yes", 8, True),
        ("0", 2, False), ("off", 2, False), ("No", 4, False),
    ]:  # fmt: skip
        if v is None:
            monkeypatch.delenv(ta.ENV, raising=False)
        else:
            monkeypatch.setenv(ta.ENV, v)
        assert ta.local_argmax_on(world) is want, (v, world)
    monkeypatch.delenv(ta.ENV, raising=False)
    assert ta.local_argmax_on() is True  # world defaults to 2
    monkeypatch.setenv(ta.ENV, "2")
    with pytest.raises(ValueError):
        ta.local_argmax_on(2)


def test_enable_and_ids_mode_on_a_split_head():
    from torch import nn

    from server.tensor_parallel import VocabParallelHead

    class M(nn.Module):
        pass

    m = M()
    m.lm_head = nn.Linear(4, 6)
    assert not ta.enable(m, 0)  # a replicated head stays as it is
    with ta.ids_mode(m):
        pass
    m.lm_head = VocabParallelHead(nn.Linear(4, 6), 1, 2, None)
    w = m.lm_head.weight
    assert ta.enable(m, 1) and isinstance(m.lm_head, ta.LocalArgmaxHead)
    assert m.lm_head.weight is w and m.lm_head.rank == 1 and not m.lm_head.ids
    assert ta.enable(m, 1)  # idempotent
    with ta.ids_mode(m):
        assert m.lm_head.ids
    assert not m.lm_head.ids


def test_the_sampler_takes_ids_only_on_greedy_unconstrained_rows():
    from server.batched import _sample_batch
    from server.request import Request, SamplingParams

    greedy = [Request(i, "", SamplingParams(temperature=0.0)) for i in range(3)]
    ids = torch.tensor([[5], [0], [7]])
    assert _sample_batch(ids, greedy).tolist() == [5, 0, 7]
    hot = greedy[:2] + [Request(9, "", SamplingParams(temperature=0.7))]
    with pytest.raises(RuntimeError):
        _sample_batch(ids, hot)
    greedy[1].constraint = object()
    with pytest.raises(RuntimeError):
        _sample_batch(ids, greedy)


def test_big_vocabularies_are_refused():
    with pytest.raises(ValueError, match=r"< 2\*\*24"):
        ta.gathered_argmax(torch.zeros(1, 2), None, 2, 0, 1 << 24)


# --- two gloo processes ------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(target, args, n=2, timeout=180):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=target, args=(r, n, port, q, *args)) for r in range(n)]
    for p in procs:
        p.start()
    got = [q.get(timeout=timeout) for _ in range(n)]
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    return dict(got)


def _gather_proc(rank, world, port, q, V, rows):
    import torch.distributed as dist

    from server.tensor_parallel import init_process

    torch.set_num_threads(1)
    group, _ = init_process(rank, world, port, "cpu")
    try:
        g = torch.Generator().manual_seed(7)
        full = torch.randn(rows, V, generator=g)
        coarse = (torch.randint(0, 3, (rows, V), generator=g) - 5).float()
        out = []
        # maxima on two ranks that differ only past fp16's precision: the
        # pair must carry the full float32 value
        near = torch.full((rows, V), -1.0)
        n = -(-V // world)
        near[:, 1] = 1.0
        near[:, n + 1] = torch.nextafter(torch.tensor(1.0), torch.tensor(2.0))
        # maxima at odd indices on every rank, above 2,048 when the vocabulary
        # allows (fp16 holds integers exactly only to 2,048, bf16 to 256):
        # the index must travel as float32
        spread = torch.full((rows, V), -1.0)
        for j in range(rows):
            if V > 4096:
                at = 2049 + 2 * ((j * 977) % ((V - 2050) // 2))  # odd, > 2,048
            else:
                at = (2 * j + 1) % V
            spread[j, at] = 3.0
        cases = (full, coarse, -torch.rand(rows, V, generator=g) - 1, near, spread)
        for x in cases:
            y = _shards(x, world)[rank].reshape(rows // 2, 2, -1)  # [..., n]
            tok = ta.gathered_argmax(y, group, world, rank, V)
            out.append((tok.reshape(-1).tolist(), x.argmax(-1).tolist()))
        q.put((rank, out))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "world,V", [(2, 258), (2, 7), (3, 100), (2, 151936), (3, 4099)]
)
def test_the_gathered_argmax_on_gloo_ranks(world, V):
    got = _spawn(_gather_proc, (V, 16), n=world)
    for rank in range(world):
        for tok, ref in got[rank]:
            assert tok == ref
    if V > 4096:
        # the case the float32 index exists for: winners past fp16's 2,048
        # and odd, so a narrower index type rounds them away
        spread = got[0][-1][1]
        assert all(t > 2048 and t % 2 for t in spread)
        assert len(set(spread)) == len(spread)
    assert all(got[r] == got[0] for r in range(world))


class OnlyFive:
    """A stand-in decoding constraint (rank 0 only, as with the real one):
    every token but 5 is masked."""

    def apply(self, row):
        row.fill_(float("-inf"))
        row[5] = 0.0

    def advance(self, tok):
        assert tok == 5


def _serve_proc(rank, world, port, q, fused, local, hot, con=False):
    import torch.distributed as dist

    from server.tensor_parallel import init_process, load_runner, worker_loop

    torch.set_num_threads(1)
    group, tp = init_process(rank, world, port, "cpu")
    base = tiny_runner()
    r = load_runner(
        "tiny", rank, world, group, tp, "cpu", torch.float32,
        model=base.model, tokenizer=base.tokenizer,
    )  # fmt: skip
    try:
        if rank == 0:
            torch.manual_seed(1234)
            out, st = _drive_state(r, fused, local, hot, con)
            tp.send(("stop",))
            q.put(
                (
                    0,
                    (
                        out,
                        st.ids_steps,
                        st.local_argmax,
                        type(r.model.lm_head).__name__,
                        st.total_steps,
                    ),
                )
            )
        else:
            worker_loop(r)
            q.put((1, (tp.mismatches, type(r.model.lm_head).__name__)))
    finally:
        dist.destroy_process_group()


def _drive_state(runner, fused, local, hot, con=False):
    """tests.test_tensor_parallel._drive's sequence, keeping the state; with
    hot, the late request samples (temperature 0.8, 4 tokens)."""
    from server.kernels import paged_attention_triton as pat
    from server.paged_exec import PagedBatchState
    from server.request import Request, SamplingParams

    if fused:
        pat.use_triton_attention(runner.model)
    st = PagedBatchState(
        runner, num_blocks=64, block_size=4, fused=fused, local_argmax=local
    )
    mk = lambda i, p, t=0.0, n=10: Request(  # noqa: E731
        i, p, SamplingParams(max_tokens=n, temperature=t, ignore_eos=True)
    )
    reqs = [mk(i, p) for i, p in enumerate(PROMPTS)]
    if con:
        reqs[1].constraint = OnlyFive()
    st.add(reqs)
    late = mk(9, LATE, 0.8, 4) if hot else mk(9, LATE)
    steps = 0
    while st.size:
        done = sorted(st.step())
        if done:
            st.evict(done)
        steps += 1
        if steps == 3:
            st.add([late])
    st.total_steps = steps
    return [r.output_tokens for r in reqs + [late]], st


@pytest.mark.parametrize("fused", [False, True])
def test_greedy_serving_with_the_local_argmax_is_token_identical(fused, monkeypatch):
    monkeypatch.setenv("NANOSERVE_TP_VOCAB_HEAD", "1")
    ref = _drive(tiny_runner(), fused)
    got = _spawn(_serve_proc, (fused, True, False))
    out, ids_steps, local, head, total = got[0]
    mismatches, worker_head = got[1]
    assert local and head == worker_head == "LocalArgmaxHead"
    assert out == ref and mismatches == 0
    assert ids_steps == total >= 10  # every decode step took it


def test_a_sampled_row_falls_back_to_the_full_gather(monkeypatch):
    monkeypatch.setenv("NANOSERVE_TP_VOCAB_HEAD", "1")
    # unset: the worker's own default would be on, so an off arm that reaches
    # the worker shows it took rank 0's choice ("init"), not its own
    monkeypatch.delenv("NANOSERVE_TP_LOCAL_ARGMAX", raising=False)
    on = _spawn(_serve_proc, (True, True, True))
    off = _spawn(_serve_proc, (True, False, True))
    out_on, ids_on, local_on, _, total = on[0]
    out_off, ids_off, local_off, head_off, _ = off[0]
    assert local_on and not local_off and head_off == "VocabParallelHead"
    # the ranks agree: a worker on another arm would run other collectives
    assert on[1][1] == "LocalArgmaxHead" and off[1][1] == "VocabParallelHead"
    # same seed, same sampled tokens: the steps with the sampled row ran the
    # full gather either way; the others are greedy and exact
    assert out_on == out_off
    assert ids_off == 0 and 0 < ids_on
    # the sampled row (4 tokens: one from its prefill, then 3 decode steps)
    # held the batch on the full gather for exactly those 3 steps
    assert ids_on == total - 3


def test_the_switch_reaches_the_state_from_the_environment(monkeypatch):
    monkeypatch.setenv("NANOSERVE_TP_VOCAB_HEAD", "1")
    monkeypatch.setenv(ta.ENV, "1")
    got = _spawn(_serve_proc, (True, None, False))
    assert (
        got[0][2] and got[0][3] == "LocalArgmaxHead" and got[1][1] == "LocalArgmaxHead"
    )


def test_the_default_and_the_off_switch_reach_both_ranks(monkeypatch):
    """Unset: the state at two ranks takes the local argmax, on both ranks'
    heads. NANOSERVE_TP_LOCAL_ARGMAX=0: the full gather. On the greedy
    fixtures (fused and not) the tokens are identical, and identical to one
    process."""
    monkeypatch.setenv("NANOSERVE_TP_VOCAB_HEAD", "1")
    for fused in (False, True):
        ref = _drive(tiny_runner(), fused)
        monkeypatch.delenv(ta.ENV, raising=False)
        on = _spawn(_serve_proc, (fused, None, False))
        monkeypatch.setenv(ta.ENV, "0")
        off = _spawn(_serve_proc, (fused, None, False))
        out_on, ids_on, local_on, head_on, total = on[0]
        out_off, ids_off, local_off, head_off, _ = off[0]
        assert local_on and head_on == on[1][1] == "LocalArgmaxHead"
        assert not local_off and head_off == off[1][1] == "VocabParallelHead"
        assert ids_on == total >= 10 and ids_off == 0
        assert out_on == out_off == ref
        assert on[1][0] == off[1][0] == 0  # no worker mismatches


def test_local_argmax_needs_tensor_parallel():
    from server.paged_exec import PagedBatchState

    with pytest.raises(ValueError):
        PagedBatchState(tiny_runner(), num_blocks=16, block_size=4, local_argmax=True)
    st = PagedBatchState(tiny_runner(), num_blocks=16, block_size=4)
    assert not st.local_argmax and not st.ids_step_ok()


def test_a_constrained_row_falls_back_and_the_workers_follow(monkeypatch):
    """The constraint lives on rank 0 only, so rank 0 must tell the workers
    to gather the full logits; a worker deciding alone would run the other
    collective."""
    monkeypatch.setenv("NANOSERVE_TP_VOCAB_HEAD", "1")
    ref = _drive(tiny_runner(), True)
    got = _spawn(_serve_proc, (True, True, False, True), timeout=120)
    out, ids_steps, local, _, total = got[0]
    assert local and out[1] == [5] * 10
    assert out[:1] + out[2:] == ref[:1] + ref[2:]
    # the constrained row (10 tokens: its prefill, then 9 decode steps)
    # held the batch on the full gather for those 9 steps
    assert ids_steps == total - 9 > 0


def _head_proc(rank, world, port, q, V, bias):
    import torch.distributed as dist
    from torch import nn

    from server.tensor_parallel import VocabParallelHead, init_process

    torch.set_num_threads(1)
    group, _ = init_process(rank, world, port, "cpu")
    try:
        torch.manual_seed(3)
        full = nn.Linear(16, V, bias=bias)
        if bias:
            with torch.no_grad():
                full.bias.mul_(40.0)  # the bias decides most rows
        x = torch.randn(4, 2, 16)
        head = ta.LocalArgmaxHead(VocabParallelHead(full, rank, world, group), rank)
        with torch.no_grad():
            logits = head(x)
            head.ids = True
            ids = head(x)
        q.put((rank, (ids.squeeze(-1).tolist(), full(x).argmax(-1).tolist(),
                      logits.argmax(-1).tolist(), ids.dtype == torch.long)))  # fmt: skip
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("V,bias", [(258, True), (7, True), (100, False)])
def test_the_head_in_ids_mode_on_gloo_ranks(V, bias):
    """The split head's own forward: its bias goes into the local argmax,
    and ids mode gives the full head's argmax on every rank."""
    got = _spawn(_head_proc, (V, bias))
    for rank in range(2):
        ids, ref, via_logits, is_long = got[rank]
        assert is_long and ids == ref == via_logits


def test_enable_refuses_big_vocabularies_and_logs_the_head(capsys):
    from torch import nn

    from server.tensor_parallel import VocabParallelHead

    class M(nn.Module):
        pass

    m = M()
    m.lm_head = VocabParallelHead(nn.Linear(4, 6), 0, 2, None)
    m.lm_head.out_features = 1 << 24
    with pytest.raises(ValueError, match=r"< 2\*\*24"):
        ta.enable(m, 0)
    m.lm_head.out_features = (1 << 24) - 1
    assert ta.enable(m, 0)
    err = capsys.readouterr().err
    assert "nanoserve tp rank 0/2: lm_head LocalArgmaxHead [3, 4]" in err


def test_the_sampler_refuses_wide_long_logits():
    from server.batched import _sample_batch
    from server.request import Request, SamplingParams

    reqs = [Request(i, "", SamplingParams(temperature=0.0)) for i in range(2)]
    with pytest.raises(RuntimeError, match="width 5"):
        _sample_batch(torch.zeros(2, 5, dtype=torch.long), reqs)


class StubGraphs:
    """Stands in for GraphedDecode on CPU: records which recording each step
    asked for, and returns what that recording returns (token ids from the
    ids-mode recording, logits from the other)."""

    cap = 1 << 20

    def __init__(self, vocab):
        self.vocab, self.alts = vocab, []

    def bucket_for(self, B):
        return B

    def step(self, B, last, pos, tables, lens, alt=False):
        self.alts.append(alt)
        if alt:
            return torch.full((B, 1, 1), 7, dtype=torch.long)
        out = torch.zeros(B, 1, self.vocab)
        out[..., 9] = 1.0
        return out


def test_the_graphed_step_replays_the_ids_recording_only_on_ids_steps():
    """forward_async picks the ids-mode recording exactly when the step runs
    in ids mode: all-greedy steps get token ids (7), steps with a sampled row
    get logits (argmax 9 for the greedy rows)."""
    from torch import nn

    from server.kernels import paged_attention_triton as pat
    from server.paged_exec import PagedBatchState
    from server.request import Request, SamplingParams
    from server.tensor_parallel import VocabParallelHead

    runner = tiny_runner()
    pat.use_triton_attention(runner.model)
    st = PagedBatchState(runner, num_blocks=64, block_size=4, fused=True)
    mk = lambda i, t, n: Request(  # noqa: E731
        i, "hello there", SamplingParams(max_tokens=n, temperature=t, ignore_eos=True)
    )
    reqs = [mk(0, 0.0, 6), mk(1, 0.9, 3), mk(2, 0.0, 6)]
    st.add(reqs)  # the prefill runs the real head
    V = runner.model.lm_head.out_features
    lin = nn.Linear(runner.model.lm_head.in_features, V, bias=False)
    runner.model.lm_head = ta.LocalArgmaxHead(VocabParallelHead(lin, 0, 1, None), 0)
    st.local_argmax = True
    st._graphed = StubGraphs(V)
    while st.size:
        done = sorted(st.step())
        if done:
            st.evict(done)
    # the sampled row (3 tokens: its prefill, then 2 decode steps) holds the
    # first 2 steps on the logits recording; the other 3 replay ids
    assert st._graphed.alts == [False, False, True, True, True]
    assert st.ids_steps == 3 and not runner.model.lm_head.ids
    for r in (reqs[0], reqs[2]):
        assert r.output_tokens[1:] == [9, 9, 7, 7, 7]


@pytest.mark.parametrize("world", [2, 4])
def test_the_state_asks_the_switch_for_its_group_size(world, monkeypatch):
    """PagedBatchState resolves the default for its own tensor-parallel size
    (off at 4 ranks, unmeasured), not for two ranks."""
    import types

    from server.paged_exec import PagedBatchState

    seen = []

    class Seen(Exception):
        pass

    def on(*args, **kw):
        seen.append((args, kw))
        raise Seen

    monkeypatch.setattr(ta, "local_argmax_on", on)
    runner = types.SimpleNamespace(
        tp=types.SimpleNamespace(rank=0, world=world), lora=None, model=None
    )
    with pytest.raises(Seen):
        PagedBatchState(runner, num_blocks=8, block_size=4)
    assert seen == [((world,), {})]


def test_compare_has_a_full_gather_arm():
    """nanoserve_default_tp takes the server's default (the local argmax at
    two ranks); nanoserve_default_tp_fg sets the full gather the earlier
    tensor-parallel rows measured."""
    from bench import compare

    a = compare.parse_args(
        ["--servers", "nanoserve_default_tp", "nanoserve_default_tp_fg",
         "--workload", "short", "--max-tokens", "128", "--tp", "2"]
    )  # fmt: skip
    base = compare.server_spec("nanoserve_default_tp", a, 32)
    fg = compare.server_spec("nanoserve_default_tp_fg", a, 32)
    assert fg.cmd == base.cmd
    assert fg.env == {**base.env, "NANOSERVE_TP_LOCAL_ARGMAX": "0"}
    assert "NANOSERVE_TP_LOCAL_ARGMAX" not in base.env
    assert fg.name == base.name + "+full_gather"
    # the L4 rows' arm: the LM head replicated on every rank
    a2 = compare.parse_args(
        ["--servers", "nanoserve_default_tp", "nanoserve_default_tp_rep",
         "--workload", "short", "--max-tokens", "128", "--tp", "2"]
    )  # fmt: skip
    env_before = dict(os.environ)
    rep = compare.server_spec("nanoserve_default_tp_rep", a2, 32)
    assert rep.cmd == base.cmd
    assert rep.env == {**base.env, "NANOSERVE_TP_VOCAB_HEAD": "0"}
    assert rep.name == base.name + "+replicated_head"
    assert dict(os.environ) == env_before  # the knob stays in the server's env
    # every nanoserve arm sets its knobs in its own env, never this process's
    names = [n for n in compare.SERVERS if n.startswith("nanoserve")]
    a3 = compare.parse_args(
        ["--servers", *names, "--workload", "short", "--max-tokens", "128", "--tp", "2"]
    )
    for n in names:
        spec = compare.server_spec(n, a3, 32)
        assert dict(os.environ) == env_before, n
        assert spec.env is not os.environ, n


def test_repro_t4_tensor_parallel_parts_keep_the_head_replicated():
    """scripts/repro_t4.py runs HEAD; its tensor-parallel parts reproduce
    the full-gather rows."""
    import importlib.util

    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "repro_t4.py"
    spec = importlib.util.spec_from_file_location("repro_t4_fg", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.REPLICATED_HEAD == {"NANOSERVE_TP_VOCAB_HEAD": "0"}
    seen = []
    m.compare = lambda name, servers, engine, extra, env=None: (
        seen.append((name, extra, env)) or 0
    )
    m.profile = lambda name, cmd, env=None, cap_s=None: (
        seen.append((name, cmd, env)) or 0
    )
    m.tp_l4()
    m.tp_graph_l4()
    tp = [x for x in seen if "--tp 2" in x[1]]
    assert {x[0] for x in tp} >= {"tp_check", "tpg_one_first", "tpg_tp_first"}
    assert len([x for x in tp if x[0].startswith("tp_") and x[0] != "tp_check"]) >= 2
    for name, _, env in tp:
        assert env["NANOSERVE_TP_VOCAB_HEAD"] == "0", name
        assert "NANOSERVE_TP_LOCAL_ARGMAX" not in env, name


def test_the_earlier_tensor_parallel_rows_name_the_arm_they_measured():
    """The L4 tensor-parallel row predates the vocabulary split (a
    replicated head, no gather: NANOSERVE_TP_VOCAB_HEAD=0); the 7B-on-two-T4s
    row measured the split head's full gather (NANOSERVE_TP_LOCAL_ARGMAX=0).
    The README and tp_graph.md say which."""
    root = pathlib.Path(__file__).resolve().parents[1]
    lines = (root / "README.md").read_text().splitlines()
    l4 = [r for r in lines if r.startswith("| Tensor parallel, two GPUs vs one")]
    t4 = [r for r in lines if r.startswith("| 7B on two T4s vs vLLM")]
    assert len(l4) == 1 and len(t4) == 1
    l4, t4 = l4[0].split("|")[1], t4[0].split("|")[1]
    assert "measured before the LM head was split by vocabulary" in l4
    assert (
        "every rank computed the full logits from a replicated head, with no gather"
        in l4
    )
    assert "`NANOSERVE_TP_VOCAB_HEAD=0` reproduces that arm" in l4
    assert "full logits gather" not in l4 and "LOCAL_ARGMAX" not in l4
    assert "measured with the full logits gather" in t4
    assert "`NANOSERVE_TP_LOCAL_ARGMAX=0` reproduces that arm" in t4
    prose = " ".join("\n".join(lines).split())
    assert (
        "both arms as they were then (the compiled engine with the tensor-core"
        " kernel, and a replicated LM head on every rank, before the head was"
        " split by vocabulary; `NANOSERVE_TP_VOCAB_HEAD=0` reproduces it)"
    ) in prose
    doc = " ".join((root / "docs" / "tp_graph.md").read_text().split())
    i = doc.index(
        "## Since (2026-12-24): the LM head is split, and the local argmax is"
        " the default at two ranks"
    )
    since = doc[i:]
    for t in (
        "The runs above used the engine at their pinned commit (0328ffed),",
        "before the LM head was split by vocabulary (8658d313): every rank"
        " computed the full logits from a replicated head, with no gather.",
        "`NANOSERVE_TP_VOCAB_HEAD=0` reproduces it;",
        "scripts/l4_tp_graph.py pins its commit.",
        "so its tensor-parallel parts now set `NANOSERVE_TP_VOCAB_HEAD=0`.",
    ):
        assert t in since, t
    assert "LOCAL_ARGMAX=0` reproduces" not in since
