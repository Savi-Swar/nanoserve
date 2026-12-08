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


def _within_fp32_bound(got, y, x, A, B, scale, slots):
    """got is y + scale B (A x) computed in fp32 in some order and rounded
    once to fp16. Against the float64 result it may be off by one fp16 step
    plus fp32's summation error, at most (K + R + 2) units of 2^-24 times
    the sum of the terms' magnitudes. A "one fp16 step" rule alone fails
    where y and the delta nearly cancel: the result is small, its fp16 step
    finer than fp32's error on the large terms (T4, 2026-12-08: 3 elements
    of 49152 at M 32, N 1536, K 1536)."""
    d = torch.float64
    exact = ld.reference_delta(y.to(d), x.to(d), A, B, scale, slots)
    a, b = A.index_select(0, slots).to(d), B.index_select(0, slots).to(d)
    s = scale.index_select(0, slots).to(d)
    terms = torch.bmm(a.abs(), x.to(d).abs().unsqueeze(2)) * s.abs()[:, None, None]
    mag = y.to(d).abs() + torch.bmm(b.abs(), terms).squeeze(2)
    K, R = A.shape[2], A.shape[1]
    e16 = exact.to(torch.float16).abs()
    inf = torch.tensor(float("inf"), dtype=torch.float16, device=e16.device)
    step = (torch.nextafter(e16, inf) - e16).to(d)
    tol = step + (K + R + 2) * 2.0**-24 * mag
    return bool(((got.to(d) - exact).abs() <= tol).all())


def _near_reference(got, want):
    """(share of elements more than one fp16 step from the reference, share
    bitwise equal to it). The fp32 bound is wide (about 11 fp16 steps at
    K 1536): a precision bug confined to one slot or one column block stays
    inside it. Against the reference, a correct order is bitwise equal
    almost everywhere and more than a step off only where the result nearly
    cancels (3 of 49152 at the T4's failing shape, on CPU)."""
    inf = torch.tensor(float("inf"), dtype=want.dtype, device=want.device)
    step = torch.nextafter(want.abs(), inf) - want.abs()
    off = ((got - want).abs() > step).float().mean().item()
    return off, (got == want).float().mean().item()


def _kernel_order(y, x, A, B, scale, slots, block_k=256, t16_slot=None):
    """The kernel's summation order on CPU in fp32: t over K in chunks of
    block_k, then each column's sum over R, then y plus it, rounded once.
    t16_slot: a bug for the tests, t rounded to fp16 on that slot's rows
    (-1: on every row)."""
    a, b = A.index_select(0, slots).float(), B.index_select(0, slots).float()
    t = torch.zeros(a.shape[0], a.shape[1])
    for k in range(0, a.shape[2], block_k):
        t += (a[:, :, k : k + block_k] * x.float()[:, None, k : k + block_k]).sum(-1)
    t = t * scale.index_select(0, slots)[:, None]
    if t16_slot is not None:  # -1: every row
        rows = slots == t16_slot if t16_slot >= 0 else slots >= 0
        t[rows] = t[rows].half().float()
    return (y.float() + (b * t[:, None, :]).sum(-1)).to(y.dtype)


def test_the_cuda_oracle_allows_another_order_and_catches_a_lost_term():
    """The inputs of the CUDA run that failed (Modal T4, slots arange(M) % S;
    the test has since moved row 0 off slot 0), on CPU: the kernel's
    order differs from the reference by more than one fp16 step on a few
    cancelling elements, and is within the bound; a kernel that loses one
    K chunk is not."""
    M, N, K = 32, 1536, 1536
    g = torch.Generator().manual_seed(M + N)
    S, R = 9, 16
    A = (torch.randn(S, R, K, generator=g) * 0.05).half()
    B = (torch.randn(S, N, R, generator=g) * 0.05).half()
    A[0].zero_()
    B[0].zero_()
    scale = torch.tensor([0.0] + [2.0] * (S - 1))
    x = torch.randn(M, K, generator=g).half()
    y = torch.randn(M, N, generator=g).half()
    slots = torch.arange(M) % S
    ref = ld.reference_delta(y, x, A, B, scale, slots)
    got = _kernel_order(y, x, A, B, scale, slots)
    inf = torch.tensor(float("inf")).half()
    step = torch.nextafter(ref.abs(), inf) - ref.abs()
    assert bool(((got - ref).abs() > step).any())  # the old rule fails here
    assert _within_fp32_bound(ref, y, x, A, B, scale, slots)
    assert _within_fp32_bound(got, y, x, A, B, scale, slots)
    off, equal = _near_reference(got, ref)
    assert 0 < off < 1e-3 and equal > 0.99
    # t rounded to fp16 on one slot's rows: inside the bound, caught by the
    # share of elements more than a step from the reference
    bug = _kernel_order(y, x, A, B, scale, slots, t16_slot=3)
    assert _within_fp32_bound(bug, y, x, A, B, scale, slots)
    assert _near_reference(bug, ref)[0] >= 1e-3
    # the same bug on every row: the bitwise share falls well below 0.99
    everywhere = _kernel_order(y, x, A, B, scale, slots, t16_slot=-1)
    assert _near_reference(everywhere, ref)[1] < 0.99
    lost = x.clone()
    lost[:, -256:] = 0  # the last K chunk never summed
    assert not _within_fp32_bound(
        _kernel_order(y, lost, A, B, scale, slots), y, x, A, B, scale, slots
    )


def test_near_reference_counts_two_steps_off_and_not_one():
    """_near_reference's own rule: an element exactly one fp16 step from the
    reference is not counted, one exactly two steps off is."""
    g = torch.Generator().manual_seed(7)
    want = torch.randn(4, 250, generator=g).half()
    inf = torch.tensor(float("inf")).half()
    one = torch.nextafter(want, inf)
    two = torch.nextafter(one, inf)
    assert _near_reference(want, want) == (0.0, 1.0)
    assert _near_reference(one, want) == (0.0, 0.0)
    got = want.clone()
    got[0, :10] = two[0, :10]  # 10 of 1000 elements two steps up
    off, equal = _near_reference(got, want)
    assert (off, equal) == pytest.approx((10 / 1000, 990 / 1000))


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
    slots = ((torch.arange(M) + 1) % S).cuda()  # row 0 on an adapter, not slot 0
    want = ld.reference_delta(y, x, A, B, scale, slots)
    y0 = y.clone()
    calls = ld.KERNEL_CALLS
    ld.lora_delta_(y, x, A, B, scale, slots, cfg)
    assert ld.KERNEL_CALLS == calls + 1
    assert _within_fp32_bound(want, y0, x, A, B, scale, slots)  # the oracle itself
    assert _within_fp32_bound(y, y0, x, A, B, scale, slots)
    # the same math in another order: bitwise equal almost everywhere, more
    # than a step off only on the rare cancelling element
    off, equal = _near_reference(y, want)
    assert off < 1e-3 and equal > 0.99
    assert torch.equal(y[slots == 0], y0[slots == 0])
