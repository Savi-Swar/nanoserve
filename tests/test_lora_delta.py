"""server/kernels/lora_delta.py: the kernel's arithmetic in torch against
the plain per-row math, the launcher's fallback, and (on Linux, where Triton
installs) that the kernel compiles for the T4's target without a GPU."""

import pytest
import torch

from server.kernels import lora_delta as ld


def _bank(S=5, R=4, K=24, N=40, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(S, R, K, generator=g).to(dtype)
    B = torch.randn(S, N, R, generator=g).to(dtype)
    A[0].zero_()
    B[0].zero_()
    scale = torch.tensor([0.0, 2.0, 0.5, 1.0, 4.0][:S])
    return A, B, scale


def _plain(y, x, A, B, scale, slots):
    """Row by row in float64: y + scale * B (A x)."""
    out = y.double().clone()
    for m, s in enumerate(slots.tolist()):
        out[m] += scale[s].double() * (B[s].double() @ (A[s].double() @ x[m].double()))
    return out


def test_reference_is_the_per_row_math():
    A, B, scale = _bank()
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(6, 24, generator=g), torch.randn(6, 40, generator=g)
    slots = torch.tensor([3, 0, 1, 1, 4, 2])
    got = ld.reference_delta(y, x, A, B, scale, slots)
    torch.testing.assert_close(
        got.double(), _plain(y, x, A, B, scale, slots), rtol=1e-5, atol=1e-5
    )
    assert torch.equal(got[1], y[1])  # slot 0: the row is untouched
    assert not torch.equal(got[0], y[0])
    assert got.dtype == y.dtype and got is not y


def test_reference_rounds_once_in_fp16():
    # products and sum in fp32, one rounding: equal to the float64 result
    # rounded to fp16 except where fp32 itself lands on the other side of a
    # tie, and never further than one fp16 step
    A, B, scale = _bank(dtype=torch.float16, seed=2)
    g = torch.Generator().manual_seed(3)
    x = torch.randn(8, 24, generator=g).half()
    y = torch.randn(8, 40, generator=g).half()
    slots = torch.tensor([1, 2, 3, 4, 0, 1, 2, 3])
    got = ld.reference_delta(y, x, A, B, scale, slots)
    want = _plain(y, x, A, B, scale, slots).half()
    assert got.dtype == torch.float16
    assert (got == want).float().mean() > 0.99
    step = torch.nextafter(want.abs(), torch.tensor(float("inf")).half()) - want.abs()
    assert bool(((got - want).abs() <= step).all())
    assert torch.equal(got[4], y[4])  # slot 0 survives the fp32 round trip


def test_launcher_adds_in_place_through_a_view_without_triton_on_cpu():
    A, B, scale = _bank()
    g = torch.Generator().manual_seed(4)
    x3, y3 = torch.randn(3, 1, 24, generator=g), torch.randn(3, 1, 40, generator=g)
    slots = torch.tensor([2, 0, 4])
    want = ld.reference_delta(y3[:, 0], x3[:, 0], A, B, scale, slots)
    before = (ld.KERNEL_CALLS, ld.REFERENCE_CALLS)
    out = ld.lora_delta_(y3[:, 0], x3[:, 0], A, B, scale, slots)
    assert (ld.KERNEL_CALLS, ld.REFERENCE_CALLS) == (before[0], before[1] + 1)
    assert torch.equal(y3[:, 0], want) and torch.equal(out, want)  # y3 itself changed


class _OnCuda:
    """A tensor that says it is on CUDA (kernel_ok reads only metadata)."""

    def __init__(self, t):
        self.t = t
        self.is_cuda = True
        self.shape, self.dtype = t.shape, t.dtype

    def stride(self, *a):
        return self.t.stride(*a)


def test_kernel_is_refused_off_cuda_and_for_ranks_it_cannot_tile(monkeypatch):
    A, B, scale = _bank()  # rank 4
    x, y = torch.zeros(2, 24), torch.zeros(2, 40)
    slots = torch.tensor([1, 2])
    assert not ld.kernel_ok(y, x, A, B, slots)  # CPU tensors
    monkeypatch.setattr(ld, "HAS_TRITON", True)
    assert ld.kernel_ok(_OnCuda(y), x, A, B, slots)
    for R in (3, 6, 12):  # tl.arange cannot tile a rank that is not 2^k
        A3, B3 = torch.zeros(5, R, 24), torch.zeros(5, 40, R)
        assert not ld.kernel_ok(_OnCuda(y), x, A3, B3, slots)
    assert not ld.kernel_ok(_OnCuda(y), x, A, B, slots.int())
    assert not ld.kernel_ok(_OnCuda(y), x.t().contiguous().t(), A, B, slots)


def test_shapes_that_do_not_fit_are_refused_before_any_launch():
    A, B, scale = _bank()  # S 5, R 4, K 24, N 40
    x, y = torch.zeros(2, 24), torch.zeros(2, 40)
    slots = torch.tensor([1, 2])
    ld.check_shapes(y, x, A, B, scale, slots)
    bad = {
        "x": (y, torch.zeros(2, 23), A, B, scale, slots),
        "slots": (y, x, A, B, scale, torch.tensor([1, 2, 3])),
        "B": (torch.zeros(2, 41), x, A, B, scale, slots),
        "scale": (y, x, A, B, scale[:4], slots),
    }
    for name, args in bad.items():
        with pytest.raises(ValueError, match=name):
            ld.lora_delta_(*args)


def test_split_len_covers_n_in_whole_blocks():
    assert ld.split_len(1536, 0, 256) == 1536  # one program per row
    assert ld.split_len(1500, 0, 256) == 1536
    assert ld.split_len(1536, 512, 256) == 512
    assert ld.split_len(1536, 300, 256) == 512
    assert ld.split_len(256, 0, 256) == 256


def test_env_flag(monkeypatch):
    monkeypatch.delenv("NANOSERVE_LORA_KERNEL", raising=False)
    assert not ld.env_enabled()
    monkeypatch.setenv("NANOSERVE_LORA_KERNEL", "0")
    assert not ld.env_enabled()
    monkeypatch.setenv("NANOSERVE_LORA_KERNEL", "1")
    assert ld.env_enabled()


def test_cfg_from_env(monkeypatch):
    monkeypatch.delenv("NANOSERVE_LORA_KERNEL_CFG", raising=False)
    assert ld.cfg_from_env() is None
    monkeypatch.setenv("NANOSERVE_LORA_KERNEL_CFG", '{"block_k": 128, "n_split": 512}')
    assert ld.cfg_from_env() == {"block_k": 128, "n_split": 512}
    from server.lora import LoRABank
    from tests.tiny import tiny_runner

    assert LoRABank(tiny_runner().model, max_adapters=2, max_rank=4).cfg == {
        "block_k": 128,
        "n_split": 512,
    }
    for bad in (
        '{"block": 128}',
        '{"block_k": "big"}',
        '{"block_k": true}',
        '{"block_k": 96}',
        '{"block_n": 0}',
        '{"num_warps": 3}',
        '{"n_split": -1}',
    ):
        monkeypatch.setenv("NANOSERVE_LORA_KERNEL_CFG", bad)
        with pytest.raises(ValueError):
            ld.cfg_from_env()


@pytest.mark.skipif(not ld.HAS_TRITON, reason="Triton installs on Linux only")
@pytest.mark.parametrize("rank", [8, 16])
@pytest.mark.parametrize(
    "cfg", [None, {"block_k": 128, "block_n": 128, "num_warps": 2}]
)
def test_kernel_compiles_for_the_t4_without_a_gpu(rank, cfg):
    k = ld.compile_only(capability=75, R=rank, cfg=cfg)
    assert ".target sm_75" in k.asm["ptx"]
    assert k.asm["cubin"]


@pytest.mark.skipif(
    not (ld.HAS_TRITON and torch.cuda.is_available()), reason="needs CUDA and Triton"
)
@pytest.mark.parametrize(
    "M,N,K", [(1, 1536, 1536), (8, 256, 1536), (32, 1536, 1536), (5, 1000, 777)]
)
@pytest.mark.parametrize(
    "cfg", [None, {"n_split": 512}, {"block_k": 128, "block_n": 64}]
)
def test_kernel_equals_the_reference_on_cuda(M, N, K, cfg):
    g = torch.Generator().manual_seed(M + N)
    S, R = 9, 16
    A = (torch.randn(S, R, K, generator=g) * 0.05).half().cuda()
    B = (torch.randn(S, N, R, generator=g) * 0.05).half().cuda()
    A[0].zero_()
    B[0].zero_()
    scale = torch.tensor([0.0] + [2.0] * (S - 1)).cuda()
    x = torch.randn(M, K, generator=g).half().cuda()
    y = torch.randn(M, N, generator=g).half().cuda()
    slots = (torch.arange(M) % S).cuda()
    want = ld.reference_delta(y, x, A, B, scale, slots)
    y0 = y.clone()
    calls = ld.KERNEL_CALLS
    ld.lora_delta_(y, x, A, B, scale, slots, cfg)
    assert ld.KERNEL_CALLS == calls + 1
    # fp32 sums in a different order: at most one fp16 step apart
    step = (
        torch.nextafter(want.abs(), torch.tensor(float("inf"), device="cuda").half())
        - want.abs()
    )
    assert bool(((y - want).abs() <= step).all())
    assert torch.equal(y[slots == 0], y0[slots == 0])
