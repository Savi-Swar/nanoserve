"""Multi-LoRA under CUDA graphs (server/lora.py make_static, the graphed
branch of server/paged_exec.py), no GPU needed for most of it.

A captured decode step replays the kernels it recorded at the addresses it
recorded, so the bank's capturable path must read the row slots from one
fixed tensor and run the same ops whatever the rows hold. On CPU there is
no capture, so the graphed state is run with a stand-in GraphedDecode whose
"replay" reruns the bucket's forward from the static buffers: the exact
code a capture records (the bank's static path, pad rows, set_rows before
the replay), checked token for token against the eager LoRA path. The
CUDA test at the end captures for real and runs on a GPU host.
"""

from __future__ import annotations

import pytest
import torch

from server.kernels.graph_step import GraphedDecode
from server.lora import LoRABank, LoRALinear, random_adapter
from server.request import Request, SamplingParams
from tests.tiny import tiny_runner

BUCKETS = (1, 2, 4, 8)


def _req(i, prompt, adapter, n):
    r = Request(
        i, prompt, SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True)
    )
    r.adapter = adapter
    return r


@pytest.fixture
def adapters():
    base = tiny_runner()
    return {
        # alpha/r differs per adapter (2, 3, 0.5), so a slot mix-up in the
        # scale lookup changes the output
        name: random_adapter(base.model, r=r, alpha=k * r, seed=s, std=0.3)
        for name, r, s, k in (("x", 4, 1, 2.0), ("y", 2, 2, 3.0), ("z", 4, 3, 0.5))
    }


def _runner(adapters, kernel, device="cpu"):
    m = tiny_runner()
    if device != "cpu":
        m.model.to(device)
        m.device = device
    bank = LoRABank(m.model, max_adapters=4, max_rank=8, kernel=kernel)
    for name in ("x", "y"):
        bank.load(name, adapters[name])
    bank.apply_pending()
    m.lora = bank
    return m, bank


class _Replay:
    def __init__(self, g, Bp, alt=False):
        self.g, self.Bp, self.alt = g, Bp, alt

    def replay(self):
        if self.alt:
            # the alt recording was made inside alt_capture: rerun it there
            with self.g.alt_capture():
                self.g.alt_out[self.Bp] = self.g._forward(self.Bp)
        else:
            self.g.out[self.Bp] = self.g._forward(self.Bp)
        self.g.replays.append(self.Bp)


class _Uncaptured(GraphedDecode):
    """GraphedDecode without CUDA: a bucket's 'graph' reruns its forward
    from the static buffers, as a replay of the recording would."""

    def _capture(self, Bp, alt=False):
        # a recording made before the bank's static slot tensor exists would
        # bake in a per-step tensor; the executor must call make_static first.
        # The graphs get the bare model: its adapted layers lead to the bank
        banks = {
            id(x.bank): x.bank for x in self.m.modules() if isinstance(x, LoRALinear)
        }
        assert all(b.static_rows is not None for b in banks.values()), (
            "captured before make_static"
        )
        self.captured_with_lora = bool(banks)
        self.replays = getattr(self, "replays", [])
        if alt:
            self.alt[Bp] = _Replay(self, Bp, alt=True)
            self.alt_out[Bp] = self._forward(Bp)
            return
        self.graphs[Bp] = _Replay(self, Bp)
        self.out[Bp] = self._forward(Bp)  # what the capture's warmup runs

    def step(self, B, *a, **k):
        self.padded = getattr(self, "padded", 0) + (self.bucket_for(B) > B)
        return super().step(B, *a, **k)


def _schedule(m, bank, adapters, graphs):
    """Base and adapter rows mixed in a batch below its bucket; rows that
    finish move the others to new row indices (a row changes adapter); x is
    unloaded mid-flight, its slot freed when its last request leaves and
    reused by a hot load of z, admitted while y and base rows keep decoding.
    Returns every request's greedy tokens and z's slot."""
    from server.kernels import paged_attention_triton as pat
    from server.paged_exec import PagedBatchState

    prev = pat.use_triton_attention(m.model)
    try:
        st = PagedBatchState(
            m,
            num_blocks=128,
            block_size=4,
            fused=True,
            graphs=graphs,
            graph_buckets=BUCKETS,
        )
        first = [
            _req(0, "hello there", None, 10),
            _req(1, "the quick brown fox", "x", 4),
            _req(2, "a", "y", 14),
        ]
        st.add(first)  # three rows in the bucket of four
        reqs, z_slot, x_slot = list(first), None, bank.slots["x"]
        for step in range(40):
            if step == 1:
                bank.unload("x")  # in flight: the slot drains first
            if step == 6:
                assert "x" not in bank.slots  # r1 has finished and left
                bank.load("z", adapters["z"])
                more = [
                    _req(3, "lorem ipsum", "z", 8),
                    _req(4, "dolor sit amet", "y", 5),
                    _req(5, "b", None, 6),
                ]
                st.add(more)
                z_slot = bank.slots["z"]
                reqs += more
            if not st.size:
                break
            done = sorted(st.step())
            st.steps = step + 1
            if done:
                st.evict(done)
        assert not st.size
    finally:
        pat.restore_attention(m.model, prev)
    assert z_slot == x_slot  # the hot load reused the freed slot
    return [r.output_tokens for r in reqs], st


@pytest.mark.parametrize("kernel", [False, True])
def test_graphed_lora_matches_the_eager_lora_path(adapters, monkeypatch, kernel):
    from server import paged_exec
    from server.kernels import graph_step

    want, _ = _schedule(*_runner(adapters, kernel), adapters, graphs=False)

    monkeypatch.setattr(paged_exec, "_graphs_on", lambda model: True)
    monkeypatch.setattr(graph_step, "GraphedDecode", _Uncaptured)
    m, bank = _runner(adapters, kernel)
    got, st = _schedule(m, bank, adapters, graphs=True)
    g = st._graphed
    assert isinstance(g, _Uncaptured)
    assert bank.static_rows is not None and bank.static_rows.shape[0] == max(BUCKETS)
    # every decode step replayed a bucket, some of them with pad rows
    assert len(g.replays) == st.steps and g.padded > 0
    assert got == want


def test_the_adapters_change_the_graphed_output(adapters, monkeypatch):
    """Guard against a vacuous match: the graphed schedule with adapters
    differs from the same schedule with every adapter's weights zeroed."""
    from server import paged_exec
    from server.kernels import graph_step

    monkeypatch.setattr(paged_exec, "_graphs_on", lambda model: True)
    monkeypatch.setattr(graph_step, "GraphedDecode", _Uncaptured)
    got, _ = _schedule(*_runner(adapters, False), adapters, graphs=True)
    zero = {
        k: {**a, "weights": {p: (A * 0, B * 0) for p, (A, B) in a["weights"].items()}}
        for k, a in adapters.items()
    }
    flat, _ = _schedule(*_runner(zero, False), zero, graphs=True)
    assert got[0] == flat[0] and got[5] == flat[5]  # base rows
    assert got[1] != flat[1] and got[2] != flat[2] and got[3] != flat[3]


@pytest.mark.parametrize("kernel", [False, True])
def test_capturable_forward_is_the_eager_arithmetic(adapters, kernel):
    """Same rows, same projection: the static path's output equals the
    eager path's bit for bit (the cached gather and the static path share
    LoRALinear._gather; the kernel path is one call either way). Pad rows
    past the batch are slot 0 and come out as the base projection."""
    m, bank = _runner(adapters, kernel)
    sx, sy = bank.slots["x"], bank.slots["y"]
    torch.manual_seed(0)
    for lin in list(bank.layers.values())[:4]:
        x = torch.randn(4, 1, lin.base.in_features)
        bank.static_rows = None
        bank._row_slots = None
        bank.set_rows([0, sx, sy, sx])
        want = lin(x)
        bank.set_rows([0, 0, 0, 0])
        assert torch.equal(lin(x), lin.base(x))  # eager all-base shortcut
        bank.make_static(8)
        bank.set_rows([0, sx, sy, sx])
        assert torch.equal(lin(x), want)
        bank.set_rows([0, 0, 0, 0])  # no shortcut: the math runs, adds zero
        assert bank.rows is None
        assert torch.equal(lin(x), lin.base(x))
        # a batch of three in a bucket of four: the fourth row pads
        bank.set_rows([sy, sx, 0])
        assert bank.static_rows.tolist() == [sy, sx, 0, 0, 0, 0, 0, 0]
        out = lin(x)
        bank.static_rows = None
        bank._row_slots = None
        bank.set_rows([sy, sx, 0, 0])
        assert torch.equal(out, lin(x))


def test_static_slot_tensor_keeps_its_address(adapters):
    _, bank = _runner(adapters, False)
    bank.make_static(8)
    st = bank.static_rows
    ptr = st.data_ptr()
    sx, sy = bank.slots["x"], bank.slots["y"]
    for rows in ([sx], [sx, sy, 0], [0, 0], [sy] * 8, [sx, 0, sy, 0, sx]):
        bank.set_rows(rows)
        assert bank.static_rows is st and st.data_ptr() == ptr
        assert st.tolist() == rows + [0] * (8 - len(rows))
        if any(rows):
            assert bank.rows.data_ptr() == ptr  # a view, no new tensor
    # a batch wider than the largest bucket runs eagerly: its own tensor,
    # the static one untouched
    bank.set_rows([sx] * 9)
    assert bank.rows.data_ptr() != ptr and st.data_ptr() == ptr
    assert st.tolist() == [sx, 0, sy, 0, sx, 0, 0, 0]
    bank.make_static(4)  # never shrinks or moves once allocated
    assert bank.static_rows is st


def test_bank_tensors_keep_their_addresses_across_load_and_unload(adapters):
    """A replay after a hot swap reads the new weights only if a load or a
    free writes the packed banks and scale_t in place."""
    _, bank = _runner(adapters, False)
    ptrs = {g: t.data_ptr() for g, (t, _) in bank._packs.items()}
    lin_ptrs = {k: (l.A.data_ptr(), l.B.data_ptr()) for k, l in bank.layers.items()}
    scale_ptr = bank.scale_t.data_ptr()
    sx = bank.slots["x"]
    bank.unload("x")
    bank.apply_pending()
    assert float(bank.scale_t[sx]) == 0.0
    bank.load("z", adapters["z"])
    bank.apply_pending()
    assert bank.slots["z"] == sx
    assert float(bank.scale_t[sx]) == adapters["z"]["alpha"] / adapters["z"]["r"]
    assert {g: t.data_ptr() for g, (t, _) in bank._packs.items()} == ptrs
    assert {k: (l.A.data_ptr(), l.B.data_ptr()) for k, l in bank.layers.items()} == (
        lin_ptrs
    )
    assert bank.scale_t.data_ptr() == scale_ptr


def test_the_executor_takes_graphs_with_lora_and_refuses_the_rest(adapters):
    from server.paged_exec import PagedBatchState

    m, bank = _runner(adapters, False)
    # graphs on: accepted (on CPU nothing is captured, the state is fused)
    st = PagedBatchState(m, num_blocks=32, block_size=4, fused=True, graphs=True)
    assert st._graphed is None and bank.static_rows is None
    with pytest.raises(ValueError, match="prefix_cache"):
        PagedBatchState(m, num_blocks=32, block_size=4, prefix_cache=True)
    with pytest.raises(ValueError, match="compiled graph layers"):
        PagedBatchState(
            m, num_blocks=32, block_size=4, fused=True, graphs=True, graph_compile=True
        )
    m.pipeline = True
    with pytest.raises(ValueError, match="pipeline CUDA graphs"):
        PagedBatchState(m, num_blocks=32, block_size=4, fused=True, graphs=True)


def test_the_service_serves_lora_on_the_graphed_engine(tmp_path, adapters):
    from server.lora import write_peft
    from server.service import InferenceService

    write_peft(tmp_path / "x", adapters["x"])
    svc = InferenceService(
        tiny_runner(),
        engine="paged_fused_graph",
        max_batch=4,
        num_blocks=64,
        loras={"x": str(tmp_path / "x")},
    )
    try:
        assert svc.lora is not None and svc.lora.names() == ["x"]
    finally:
        svc.stop()
    with pytest.raises(ValueError, match="paged_fused_graph"):
        InferenceService(
            tiny_runner(),
            engine="paged_fused_graph_compiled",
            max_batch=4,
            num_blocks=64,
            loras={"x": str(tmp_path / "x")},
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
@pytest.mark.parametrize("kernel", [False, True])
def test_captured_graphs_with_lora_match_eager_on_cuda(adapters, kernel):
    """The real capture: the graphed state with adapters gives the eager
    LoRA state's greedy tokens through the same schedule (pad rows, a row
    changing adapter, a hot swap into a reused slot). kernel=True runs the
    Triton delta kernel inside the graphs when Triton is installed."""
    from server.kernels import lora_delta

    want, _ = _schedule(*_runner(adapters, kernel, "cuda"), adapters, graphs=False)
    m, bank = _runner(adapters, kernel, "cuda")
    calls = lora_delta.KERNEL_CALLS
    got, st = _schedule(m, bank, adapters, graphs=True)
    assert isinstance(st._graphed, GraphedDecode) and st._graphed.graphs
    assert bank.static_rows is not None and bank.static_rows.is_cuda
    if kernel and lora_delta.HAS_TRITON:
        assert lora_delta.KERNEL_CALLS > calls  # captured, not the reference
    assert got == want


def test_make_static_after_eager_rows_writes_them_on_the_next_set_rows(adapters):
    # the same rows before and after make_static: the early return for
    # unchanged rows must not leave the new static tensor on slot 0 (base)
    _, bank = _runner(adapters, False)
    rows = [bank.slots["x"], 0, bank.slots["y"]]
    bank.set_rows(rows)
    bank.make_static(4)
    bank.set_rows(rows)
    assert bank.static_rows.tolist() == rows + [0]
    assert bank.rows.data_ptr() == bank.static_rows.data_ptr()


def test_the_executor_captures_after_make_static(adapters, monkeypatch):
    from server import paged_exec
    from server.kernels import graph_step
    from server.kernels import paged_attention_triton as pat

    m, bank = _runner(adapters, False)
    monkeypatch.setattr(graph_step, "GraphedDecode", _Uncaptured)
    monkeypatch.setattr(paged_exec, "_graphs_on", lambda model: True)
    prev = pat.use_triton_attention(m.model)
    try:
        st = paged_exec.PagedBatchState(
            m,
            num_blocks=64,
            block_size=4,
            fused=True,
            graphs=True,
            graph_buckets=BUCKETS,
        )
        g = st._graphed
    finally:
        pat.restore_attention(m.model, prev)
    assert g.captured_with_lora and bank.static_rows is not None
