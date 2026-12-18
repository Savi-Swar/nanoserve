"""LoRABank(async_copy=True): a load's weights cross on a side stream and the
slot is committed only once the copy's event has completed. CUDA's stream and
event are replaced by fakes here, so the bookkeeping runs on CPU; the CUDA
check of the same path runs on the Kaggle T4 (scripts/kaggle_lora_swap.py)."""

from __future__ import annotations

import pytest
import torch

from server.lora import LoRABank, random_adapter
from tests.tiny import tiny_runner


class FakeEvent:
    made: list["FakeEvent"] = []

    def __init__(self, *a, **k):
        self.done = False
        self.syncs = 0
        FakeEvent.made.append(self)

    def record(self, stream=None):
        pass

    def query(self):
        return self.done

    def synchronize(self):
        self.syncs += 1
        self.done = True


class FakeStream:
    def __init__(self, *a, **k):
        self.waits = 0

    def wait_stream(self, other):
        self.waits += 1


class _Ctx:
    def __init__(self, s):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def fake_cuda(monkeypatch):
    FakeEvent.made = []
    monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "stream", _Ctx)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)
    return FakeEvent


@pytest.fixture
def adapters():
    base = tiny_runner()
    return {
        k: random_adapter(base.model, r=4, alpha=8.0, seed=i + 1, std=0.3)
        for i, k in enumerate("xyz")
    }


def _bank(monkeypatch, pinned=None, sets=2):
    m = tiny_runner()
    bank = LoRABank(m.model, max_adapters=3, max_rank=8, async_copy=True)
    monkeypatch.setattr(bank, "_pinning", lambda: True)
    allocs = pinned if pinned is not None else []

    def alloc(shape, dtype):
        allocs.append(shape)
        return torch.zeros(shape, dtype=dtype)

    monkeypatch.setattr(bank, "_alloc_pinned", alloc)
    bank.reserve_pinned(sets)  # what the bank does when built on a GPU
    return bank


def _A(bank, name_or_slot, li=0, proj="q_proj"):
    slot = bank.slots[name_or_slot] if isinstance(name_or_slot, str) else name_or_slot
    return bank.layers[(li, proj)].A[slot]


def test_on_by_default_and_off_on_cpu():
    bank = LoRABank(tiny_runner().model, max_adapters=2, max_rank=4)
    assert bank.async_copy is True and bank.skip_idle is True
    assert bank._pinning() is False  # the tiny model is on the CPU
    assert bank.pinned_allocs == 0 and bank._pinned == {}
    off = LoRABank(
        tiny_runner().model,
        max_adapters=2,
        max_rank=4,
        async_copy=False,
        skip_idle=False,
    )
    assert off.async_copy is False and off.skip_idle is False


def test_a_slot_is_committed_only_after_its_copy_completes(
    fake_cuda, adapters, monkeypatch
):
    bank = _bank(monkeypatch)
    bank.load("x", adapters["x"])
    e0 = bank.epoch
    bank.apply_pending()
    assert "x" not in bank.slots  # copy issued, not yet complete
    assert bank.names() == ["x"]  # listed while in flight
    (ev,) = fake_cuda.made
    bank.apply_pending()
    assert "x" not in bank.slots
    ev.done = True
    bank.apply_pending()
    assert "x" in bank.slots and bank.loads == 1
    assert bank.epoch > e0
    A, _ = adapters["x"]["weights"][(0, "q_proj")]
    assert torch.equal(_A(bank, "x")[:4], A)
    assert bank.scale[bank.slots["x"]] == pytest.approx(2.0)


def test_scale_is_set_only_at_commit(fake_cuda, adapters, monkeypatch):
    bank = _bank(monkeypatch)
    bank.load("x", adapters["x"])
    bank.apply_pending()
    slot = bank._inflight[0][1]
    assert bank.scale[slot] == 0.0  # rows naming it would add nothing yet
    fake_cuda.made[0].done = True
    bank.apply_pending()
    assert bank.scale[slot] == pytest.approx(2.0)


def test_an_in_flight_slot_is_not_handed_to_another_load(
    fake_cuda, adapters, monkeypatch
):
    bank = _bank(monkeypatch)
    bank.load("x", adapters["x"])
    bank.apply_pending()
    bank.load("y", adapters["y"])
    bank.apply_pending()
    s = [p[1] for p in bank._inflight]
    assert len(s) == 2 and s[0] != s[1]
    for ev in fake_cuda.made:
        ev.done = True
    bank.apply_pending()
    assert bank.slots["x"] != bank.slots["y"]


def test_acquire_and_has_wait_for_the_named_copy(fake_cuda, adapters, monkeypatch):
    bank = _bank(monkeypatch)
    bank.load("x", adapters["x"])
    bank.load("y", adapters["y"])
    slot = bank.acquire("x")  # issues both copies, waits for x's only
    ex, ey = fake_cuda.made
    assert ex.syncs == 1 and ey.syncs == 0
    assert slot == bank.slots["x"] and bank.refs[slot] == 1
    assert "y" not in bank.slots
    assert bank.has("y") is True
    assert ey.syncs == 1


def test_acquire_of_an_unknown_name_still_raises(fake_cuda, adapters, monkeypatch):
    bank = _bank(monkeypatch)
    bank.load("x", adapters["x"])
    with pytest.raises(KeyError):
        bank.acquire("nope")
    assert bank.has("nope") is False


def test_an_unload_of_an_in_flight_load_waits_for_it(fake_cuda, adapters, monkeypatch):
    bank = _bank(monkeypatch)
    bank.load("x", adapters["x"])
    bank.apply_pending()
    bank.unload("x")  # in flight: accepted, not a KeyError
    bank.apply_pending()
    assert bank._pending == [("unload", "x")]  # held until the copy lands
    slot = bank._inflight[0][1]
    fake_cuda.made[0].done = True
    bank.apply_pending()  # lands x, then frees it
    assert "x" not in bank.slots and not bank._inflight and not bank._pending
    assert bank.scale[slot] == 0.0
    assert torch.count_nonzero(_A(bank, slot)) == 0


def test_unload_of_an_unknown_name_raises(fake_cuda, adapters, monkeypatch):
    bank = _bank(monkeypatch)
    with pytest.raises(KeyError):
        bank.unload("x")


def test_pinned_buffers_are_reserved_once_and_reused(fake_cuda, adapters, monkeypatch):
    """Pinned memory is allocated only by reserve_pinned (when the bank is
    built, before any capture): loads take reserved buffers, a load that
    finds none stages in pageable memory and copies synchronously, and a
    landed copy's buffers go back to the pool."""
    allocs = []
    bank = _bank(monkeypatch, allocs)
    groups = len(bank._packs)
    assert len(allocs) == 2 * groups and bank.pinned_allocs == 2 * groups
    bank.load("x", adapters["x"])
    bank.load("y", adapters["y"])  # the two reserved sets are both taken
    bank.load("z", adapters["z"])  # none left: pageable, no allocation
    assert len(allocs) == 2 * groups
    staged = {p[1]: p[3] for p in bank._pending}
    assert staged["x"].get("_pinned") and staged["y"].get("_pinned")
    assert not staged["z"].get("_pinned")
    bank.apply_pending()
    assert bank.slots == {"z": 3}  # z copied synchronously, x and y in flight
    assert [p[0] for p in bank._inflight] == ["x", "y"]
    for ev in fake_cuda.made:
        ev.done = True
    bank.apply_pending()
    assert set(bank.slots) == {"x", "y", "z"}
    assert all(len(bank._pinned[g]) == 2 for g in bank._packs)  # back in the pool
    bank.unload("x")
    bank.apply_pending()
    bank.load("w", adapters["x"])  # reuses a landed set: no new allocation
    assert len(allocs) == 2 * groups
    assert bank._pending[-1][3].get("_pinned")


def test_a_refused_load_returns_its_buffers(fake_cuda, adapters, monkeypatch):
    bank = _bank(monkeypatch)
    bank.load("x", adapters["x"])
    bank.apply_pending()
    fake_cuda.made[-1].done = True
    bank.apply_pending()
    with pytest.raises(ValueError):
        bank.load("x", adapters["y"])  # already loaded
    assert all(len(bank._pinned[g]) == 2 for g in bank._packs)
    bank.load("y", adapters["y"])
    bank.load("z", adapters["z"])
    with pytest.raises(RuntimeError):
        bank.load("w", adapters["x"])  # all three slots taken
    assert all(len(bank._pinned[g]) == 0 for g in bank._packs)


def test_load_never_allocates_pinned_memory(fake_cuda, adapters, monkeypatch):
    """As a server's HTTP thread would during a capture: after the bank is
    built, no load allocates pinned memory, however many come."""
    bank = _bank(monkeypatch)
    n = bank.pinned_allocs

    def refuse(shape, dtype):
        raise AssertionError("pinned allocation after the bank was built")

    monkeypatch.setattr(bank, "_alloc_pinned", refuse)
    for round_ in range(3):
        for k in "xyz":
            bank.load(k, adapters[k])
        bank.apply_pending()
        for ev in fake_cuda.made:
            ev.done = True
        bank.apply_pending()
        assert set(bank.slots) == set("xyz")
        for k in "xyz":
            bank.unload(k)
        bank.apply_pending()
    assert bank.pinned_allocs == n


def test_a_gpu_bank_reserves_its_pool_when_built(monkeypatch):
    calls = []

    def alloc(self, shape, dtype):
        calls.append(shape)
        return torch.zeros(shape, dtype=dtype)

    monkeypatch.setattr(LoRABank, "_pinning", lambda self: self.async_copy)
    monkeypatch.setattr(LoRABank, "_alloc_pinned", alloc)
    bank = LoRABank(tiny_runner().model, max_adapters=2, max_rank=4, pinned_sets=3)
    assert len(calls) == 3 * len(bank._packs) == bank.pinned_allocs
    calls.clear()
    LoRABank(tiny_runner().model, max_adapters=2, max_rank=4, async_copy=False)
    assert calls == []


def test_the_copy_stream_waits_for_the_engine_stream(fake_cuda, adapters, monkeypatch):
    """A freed slot is zeroed on the engine's stream; the side stream must
    wait for that before writing the slot's next adapter."""
    bank = _bank(monkeypatch)
    bank.load("x", adapters["x"])
    bank.apply_pending()
    bank.load("y", adapters["y"])
    bank.apply_pending()
    assert bank._copy_stream.waits == 2


def test_async_and_sync_banks_hold_the_same_weights(fake_cuda, adapters, monkeypatch):
    a = _bank(monkeypatch)
    s = LoRABank(tiny_runner().model, max_adapters=3, max_rank=8)
    for bank in (a, s):
        for k in "xy":
            bank.load(k, adapters[k])
        bank.acquire("x")
        bank.acquire("y")
    for g in a._packs:
        assert torch.equal(a._packs[g][0], s._packs[g][0])
    assert a.slots == s.slots and a.scale == s.scale


def test_drain_lands_every_copy_and_its_held_unloads(fake_cuda, adapters, monkeypatch):
    bank = _bank(monkeypatch)
    bank.load("x", adapters["x"])
    bank.load("y", adapters["y"])
    bank.apply_pending()
    bank.unload("y")
    bank.drain()
    assert not bank._inflight and not bank._pending
    assert set(bank.slots) == {"x"}
    assert all(ev.syncs == 1 for ev in fake_cuda.made)


def test_drain_on_a_sync_bank_is_apply_pending(adapters):
    bank = LoRABank(tiny_runner().model, max_adapters=3, max_rank=8)
    bank.load("x", adapters["x"])
    bank.drain()
    assert set(bank.slots) == {"x"} and not bank._pending


# --- on a GPU (the Kaggle T4 session runs these) -----------------------------

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
def test_an_async_load_on_cuda_lands_the_sync_weights(adapters):
    def bank_on_cuda(async_copy):
        m = tiny_runner()
        m.model.to("cuda")
        return LoRABank(m.model, max_adapters=3, max_rank=8, async_copy=async_copy)

    s, a = bank_on_cuda(False), bank_on_cuda(True)
    assert a._pinning() and not s._pinning()
    for bank in (s, a):
        for k in "xy":
            bank.load(k, adapters[k])
        assert bank.has("x") and bank.has("y")  # at once: waits for the copy
    assert a._copy_stream is not None and not a._inflight
    assert all(b.is_pinned() for bufs in a._pinned.values() for b in bufs)
    for g in a._packs:
        assert torch.equal(a._packs[g][0], s._packs[g][0])


@cuda
@pytest.mark.parametrize("kernel", [False, True])
def test_captured_graphs_with_an_async_bank_match_eager_on_cuda(kernel):
    """tests/test_lora_graphs.py's schedule (a hot load of z into x's freed,
    zeroed slot, admitted at once, while y and base rows keep decoding) on
    the graphed state with async copies gives the eager sync state's tokens."""
    from tests import test_lora_graphs as tg

    base = tiny_runner()
    ads = {  # tests/test_lora_graphs.py's adapters: a scale mix-up shows
        name: random_adapter(base.model, r=r, alpha=k * r, seed=s, std=0.3)
        for name, r, s, k in (("x", 4, 1, 2.0), ("y", 2, 2, 3.0), ("z", 4, 3, 0.5))
    }
    want, _ = tg._schedule(*tg._runner(ads, kernel, "cuda"), ads, graphs=False)
    m, bank = tg._runner(ads, kernel, "cuda")
    bank.async_copy = True
    got, st = tg._schedule(m, bank, ads, graphs=True)
    assert bank._copy_stream is not None  # z crossed on the side stream
    assert st._graphed is not None and st._graphed.graphs
    assert got == want


def test_a_reused_pinned_buffer_is_zeroed_past_a_smaller_rank(fake_cuda, monkeypatch):
    """A rank-8 adapter's pinned buffers, reused for a rank-2 one, must not
    carry rank columns 2..7 of the first into the second's slot."""
    base = tiny_runner()
    big = random_adapter(base.model, r=8, alpha=8.0, seed=5, std=0.3)
    small = random_adapter(base.model, r=2, alpha=2.0, seed=6, std=0.3)
    allocs = []
    bank = _bank(monkeypatch, allocs, sets=1)  # one set: small must reuse big's
    bank.load("big", big)
    bank.drain()
    groups = len(bank._packs)
    bank.load("small", small)  # reuses big's landed buffers
    assert len(allocs) == groups and bank._pending[-1][3].get("_pinned")
    bank.drain()
    assert torch.count_nonzero(_A(bank, "small")[2:]) == 0
    B = bank.layers[(0, "q_proj")].B[bank.slots["small"]]
    assert torch.count_nonzero(B[:, 2:]) == 0


def test_a_copy_landed_by_has_bumps_the_epoch(fake_cuda, adapters, monkeypatch):
    """has() waits for the named copy at the end of apply_pending; that
    landing changes slot contents, so the epoch must move past the one the
    copy was issued at."""
    bank = _bank(monkeypatch)
    bank.load("x", adapters["x"])
    real = bank._copy_async
    seen = {}

    def issue(*a):
        real(*a)
        seen["epoch"] = bank.epoch

    monkeypatch.setattr(bank, "_copy_async", issue)
    assert bank.has("x")
    assert bank.epoch == seen["epoch"] + 2


def test_a_completed_copy_landed_by_a_later_apply_bumps_the_epoch(
    fake_cuda, adapters, monkeypatch
):
    bank = _bank(monkeypatch)
    bank.load("x", adapters["x"])
    bank.apply_pending()  # issued, not landed
    e = bank.epoch
    bank.apply_pending()  # still in flight: nothing changes
    assert bank.epoch == e
    fake_cuda.made[0].done = True
    bank.apply_pending()  # lands at the start of the call
    assert "x" in bank.slots and bank.epoch == e + 1


def test_reloading_a_draining_name_serves_it_again(fake_cuda, adapters, monkeypatch):
    """A name unloaded while a request holds it drains on its old slot; a
    load of the same name commits on a new slot and must take the name out
    of draining, or has() refuses it."""
    bank = _bank(monkeypatch)
    bank.load("x", adapters["x"])
    old = bank.acquire("x")  # lands x; a request now holds it
    bank.unload("x")
    bank.apply_pending()
    assert "x" in bank.draining and bank.has("x") is False
    bank.load("x", adapters["y"])
    assert bank.has("x") is True  # waits for the copy, then commits
    assert "x" not in bank.draining and bank.slots["x"] != old


def test_reloading_a_draining_name_on_the_sync_path(adapters):
    bank = LoRABank(tiny_runner().model, max_adapters=3, max_rank=8)
    bank.load("x", adapters["x"])
    bank.acquire("x")
    bank.unload("x")
    bank.apply_pending()
    assert bank.has("x") is False
    bank.load("x", adapters["y"])
    assert bank.has("x") is True and "x" not in bank.draining


def test_the_service_reserves_the_pool_before_its_engine_exists(
    fake_cuda, tmp_path, adapters, monkeypatch
):
    """The served bank: async copies and the all-base skip on, and every
    pinned buffer allocated before the engine (which captures graphs) is
    built, so no later load can allocate during a capture."""
    from server import service as svc_mod
    from server.lora import LoRABank, write_peft

    order = []

    def alloc(self, shape, dtype):
        order.append("pinned")
        return torch.zeros(shape, dtype=dtype)

    monkeypatch.setattr(LoRABank, "_pinning", lambda self: self.async_copy)
    monkeypatch.setattr(LoRABank, "_alloc_pinned", alloc)
    paged = svc_mod.ENGINES["paged"]

    def engine(*a, **k):
        order.append("engine")
        return paged(*a, **k)

    monkeypatch.setitem(svc_mod.ENGINES, "paged", engine)
    write_peft(tmp_path / "x", adapters["x"])
    s = svc_mod.InferenceService(
        tiny_runner(),
        engine="paged",
        max_batch=4,
        num_blocks=64,
        loras={"x": str(tmp_path / "x")},
        max_loras=2,
    )
    try:
        bank = s.lora
        assert bank.async_copy and bank.skip_idle and not bank.qkv_fused
        n = 2 * len(bank._packs)
        assert order == ["pinned"] * n + ["engine"]
        assert bank.pinned_allocs == n
    finally:
        s.stop()


@cuda
def test_loads_on_another_thread_during_a_capture_on_cuda(adapters):
    """A server's HTTP thread loads while the engine thread captures a graph
    (global capture mode, PyTorch's default). Allocating pinned memory then
    is not allowed; the bank's loads use the pool reserved when it was built
    (x, y) or pageable memory (z), so the capture and the loads both succeed
    and the weights land as a synchronous bank's do."""
    import threading

    m = tiny_runner()
    m.model.to("cuda")
    bank = LoRABank(m.model, max_adapters=3, max_rank=8)
    n = bank.pinned_allocs
    assert bank._pinning() and n == 2 * len(bank._packs)
    x = torch.zeros(4, device="cuda")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        y = x + 1  # warm the op outside the capture
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    errors, started, finished = [], threading.Event(), threading.Event()

    def loader():
        started.wait(30)
        try:
            for k in "xyz":
                bank.load(k, adapters[k])
        except Exception as e:  # noqa: BLE001 - reported below
            errors.append(e)
        finally:
            finished.set()

    t = threading.Thread(target=loader)
    t.start()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = x + 1
        started.set()
        assert finished.wait(30)
    t.join()
    assert not errors, errors
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(y, torch.ones(4, device="cuda"))
    assert bank.pinned_allocs == n
    bank.drain()
    ref = tiny_runner()
    ref.model.to("cuda")
    s = LoRABank(ref.model, max_adapters=3, max_rank=8, async_copy=False)
    for k in "xyz":
        s.load(k, adapters[k])
    s.drain()
    assert bank.slots == s.slots
    for g_ in bank._packs:
        assert torch.equal(bank._packs[g_][0], s._packs[g_][0])


def test_a_load_that_fails_while_staging_returns_its_buffers(
    fake_cuda, adapters, monkeypatch
):
    """An adapter whose shapes do not fit raises inside staging, after a
    pinned set was taken: the set goes back, so bad loads cannot drain the
    pool for the life of the server."""
    bank = _bank(monkeypatch)
    bad = {**adapters["x"], "weights": dict(adapters["x"]["weights"])}
    A, B = bad["weights"][(0, "q_proj")]
    bad["weights"][(0, "q_proj")] = (torch.zeros(A.shape[0], A.shape[1] + 1), B)
    for _ in range(3):
        with pytest.raises(RuntimeError):
            bank.load("bad", bad)
        assert all(len(bank._pinned[g]) == 2 for g in bank._packs)
    bank.load("x", adapters["x"])
    assert bank._pending[-1][3].get("_pinned")
