"""Multi-LoRA serving (server/lora.py) on the tiny random Qwen2.

The oracle for an adapter row is the base model with that adapter merged
into its weights (W + alpha/r * B @ A): greedy tokens must match exactly, in
a batch that mixes base rows and several adapters, on the gather and the
fused paths. Plus the control plane: PEFT round trip, hot load during
decode, unload that waits for in-flight requests, and the HTTP routing."""

from __future__ import annotations

import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import pytest
import torch

from server.lora import LoRABank, merged_state, random_adapter, read_peft, write_peft
from server.request import Request, SamplingParams
from tests.tiny import tiny_runner

PROMPTS = ["hello there", "the quick brown fox", "a", "lorem ipsum dolor sit"]
N = 12


def _req(i, prompt, adapter=None):
    r = Request(
        i, prompt, SamplingParams(max_tokens=N, temperature=0.0, ignore_eos=True)
    )
    r.adapter = adapter
    return r


def _run(runner, reqs, fused=False):
    from server.paged_exec import PagedBatchState

    prev = None
    if fused:
        from server.kernels import paged_attention_triton as pat

        prev = pat.use_triton_attention(runner.model)
    try:
        st = PagedBatchState(runner, num_blocks=64, block_size=4, fused=fused)
        st.add(reqs)
        while st.size:
            done = sorted(st.step())
            if done:
                st.evict(done)
    finally:
        if fused:
            pat.restore_attention(runner.model, prev)
    return [r.output_tokens for r in reqs]


def _merged_runner(adapter):
    """A fresh tiny runner (same seed) with `adapter` merged into its weights."""
    m = tiny_runner()
    for (li, proj), W in merged_state(m.model, adapter).items():
        getattr(m.model.model.layers[li].self_attn, proj).weight.data.copy_(W)
    return m


@pytest.fixture
def adapters():
    base = tiny_runner()
    return {
        "x": random_adapter(base.model, r=4, alpha=8.0, seed=1, std=0.3),
        "y": random_adapter(base.model, r=2, alpha=2.0, seed=2, std=0.3),
    }


def _with_bank(adapters, **kw):
    m = tiny_runner()
    bank = LoRABank(m.model, max_adapters=4, max_rank=8, **kw)
    for name, ad in adapters.items():
        bank.load(name, ad)
    bank.apply_pending()
    m.lora = bank
    return m, bank


def test_base_rows_unchanged_by_the_bank(adapters):
    plain = _run(tiny_runner(), [_req(i, p) for i, p in enumerate(PROMPTS)])
    m, _ = _with_bank(adapters)
    assert _run(m, [_req(i, p) for i, p in enumerate(PROMPTS)]) == plain


def test_adapter_changes_output(adapters):
    plain = _run(tiny_runner(), [_req(0, PROMPTS[1])])
    m, _ = _with_bank(adapters)
    assert _run(m, [_req(0, PROMPTS[1], "x")]) != plain


@pytest.mark.parametrize("kernel", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_mixed_batch_matches_merged_weights(adapters, fused, kernel):
    from server.kernels import lora_delta

    mix = [None, "x", "y", "x"]
    m, _ = _with_bank(adapters, kernel=kernel)
    calls = lora_delta.KERNEL_CALLS + lora_delta.REFERENCE_CALLS
    got = _run(m, [_req(i, p, a) for i, (p, a) in enumerate(zip(PROMPTS, mix))], fused)
    # the delta path ran in decode exactly when asked to
    ran = lora_delta.KERNEL_CALLS + lora_delta.REFERENCE_CALLS - calls
    assert (ran > 0) == kernel
    for i, (p, a) in enumerate(zip(PROMPTS, mix)):
        ref_runner = _merged_runner(adapters[a]) if a else tiny_runner()
        assert got[i] == _run(ref_runner, [_req(0, p)])[0], (i, a)


def test_kernel_path_follows_a_hot_swap_without_a_gather(adapters):
    """With the delta kernel a decode forward reads the bank by slot: after
    an adapter is swapped into a slot mid-batch, the next step uses the new
    weights with no gathered copy to rebuild."""
    m, bank = _with_bank(adapters, kernel=True)
    lin = bank.layers[(0, "q_proj")]
    torch.manual_seed(0)
    x = torch.randn(2, 1, lin.base.in_features)  # decode shape
    sx, sy = bank.slots["x"], bank.slots["y"]

    def ref(slots):
        idx = torch.tensor(slots)
        s = bank.scale_t[idx][:, None, None]
        return lin.base(x) + torch.bmm(
            torch.bmm(x, lin.A[idx].transpose(1, 2)) * s, lin.B[idx].transpose(1, 2)
        )

    bank.set_rows([sx, sy])
    torch.testing.assert_close(lin(x), ref([sx, sy]))
    assert lin._aT is None  # nothing was gathered
    bank.unload("y")  # no refs: its slot is freed at the next apply_pending
    bank.apply_pending()
    bank.load("z", random_adapter(m.model, r=4, alpha=4.0, seed=9, std=0.3))
    bank.set_rows([sx, sy])  # same slot list, new contents in slot sy
    assert bank.slots["z"] == sy
    got = lin(x)
    torch.testing.assert_close(got, ref([sx, sy]))
    assert not torch.allclose(got[1], lin.base(x)[1])  # row 2 is on z now
    assert lin._aT is None
    # prefill (more than one position) still takes the two-matmul path
    xp = torch.randn(2, 3, lin.base.in_features)
    idx = torch.tensor([sx, sy])
    want = lin.base(xp) + torch.bmm(
        torch.bmm(xp, lin.A[idx].transpose(1, 2)) * bank.scale_t[idx][:, None, None],
        lin.B[idx].transpose(1, 2),
    )
    torch.testing.assert_close(lin(xp), want)
    assert lin._aT is not None


def test_gather_cache_follows_rows_and_bank_changes(adapters):
    """The per-projection gather cache must match the uncached math after
    every kind of change: a steady batch keeps it, a new row order or a
    freed slot (same slot list, contents changed) rebuilds it."""
    m, bank = _with_bank(adapters)
    lin = bank.layers[(0, "q_proj")]
    torch.manual_seed(0)
    x = torch.randn(2, 3, lin.base.in_features)
    sx, sy = bank.slots["x"], bank.slots["y"]

    def ref(slots):
        idx = torch.tensor(slots)
        a, b = lin.A[idx], lin.B[idx]
        s = bank.scale_t[idx][:, None, None]
        return lin.base(x) + torch.bmm(
            torch.bmm(x, a.transpose(1, 2)) * s, b.transpose(1, 2)
        )

    bank.set_rows([sx, sy])
    torch.testing.assert_close(lin(x), ref([sx, sy]))
    epoch = bank.epoch
    bank.set_rows([sx, sy])
    assert bank.epoch == epoch  # steady batch: cache kept
    torch.testing.assert_close(lin(x), ref([sx, sy]))
    bank.set_rows([sy, sx])
    torch.testing.assert_close(lin(x), ref([sy, sx]))
    bank.set_rows([sx, sy])
    bank.unload("y")  # no refs: freed (zeroed) at the next apply_pending
    bank.set_rows([sx, sy])  # same list, slot sy now empty
    assert bank.epoch > epoch
    got = lin(x)
    torch.testing.assert_close(got, ref([sx, sy]))
    torch.testing.assert_close(got[1], lin.base(x)[1])  # row 2 is base again


def test_banks_are_slices_of_one_packed_tensor_per_width(adapters):
    m, bank = _with_bank(adapters)
    kinds = sorted((g[0], g[1]) for g in bank._packs)
    widths_in = {lin.base.in_features for lin in bank.layers.values()}
    widths_out = {lin.base.out_features for lin in bank.layers.values()}
    assert kinds == sorted(
        [("A", w) for w in widths_in] + [("B", w) for w in widths_out]
    )
    for g, (t, keys) in bank._packs.items():
        assert t.shape[0] == len(keys) and t.shape[1] == bank.max_adapters + 1
        for i, key in enumerate(keys):
            lin = bank.layers[key]
            mine = lin.A if g[0] == "A" else lin.B
            assert mine.data_ptr() == t[i].data_ptr() and mine.shape == t[i].shape
            assert mine.is_contiguous()
    # every projection is in exactly one A pack and one B pack
    for kind in "AB":
        packed = [
            k for g, (_, keys) in bank._packs.items() if g[0] == kind for k in keys
        ]
        assert sorted(packed) == sorted(bank.layers)


def test_a_reused_slot_keeps_nothing_of_the_adapter_before_it(adapters):
    """A load writes the whole slot (staged on the host, zero-padded to the
    bank's rank): a rank-2 adapter loaded into the slot a rank-4 one left
    must not see the old adapter's higher ranks."""
    m, bank = _with_bank({"x": adapters["x"]})  # rank 4
    sx = bank.slots["x"]
    lin = bank.layers[(0, "q_proj")]
    assert lin.A[sx, 2:4].abs().sum() > 0
    bank.unload("x")
    bank.apply_pending()
    assert lin.A[sx].abs().sum() == 0 and lin.B[sx].abs().sum() == 0
    assert bank.scale_t[sx] == 0
    scale_t = bank.scale_t
    bank.load("y", adapters["y"])  # rank 2, into the freed slot
    bank.apply_pending()
    assert bank.slots["y"] == sx
    assert bank.scale_t is scale_t  # written in place
    assert float(bank.scale_t[sx]) == adapters["y"]["alpha"] / adapters["y"]["r"]
    A, B = adapters["y"]["weights"][(0, "q_proj")]
    assert torch.equal(lin.A[sx, :2], A) and lin.A[sx, 2:].abs().sum() == 0
    assert torch.equal(lin.B[sx, :, :2], B) and lin.B[sx, :, 2:].abs().sum() == 0
    got = _run(m, [_req(0, PROMPTS[1], "y")])
    assert got[0] == _run(_merged_runner(adapters["y"]), [_req(0, PROMPTS[1])])[0]


def test_an_adapter_that_skips_a_projection_leaves_it_on_the_base(adapters):
    partial = {
        "r": 4,
        "alpha": 8.0,
        "weights": {
            k: v for k, v in adapters["x"]["weights"].items() if k[1] == "v_proj"
        },
    }
    m, bank = _with_bank({"p": partial})
    sp = bank.slots["p"]
    assert bank.layers[(0, "q_proj")].A[sp].abs().sum() == 0
    assert bank.layers[(0, "v_proj")].A[sp].abs().sum() > 0
    got = _run(m, [_req(0, PROMPTS[1], "p")])
    assert got[0] == _run(_merged_runner(partial), [_req(0, PROMPTS[1])])[0]


def test_peft_round_trip(tmp_path, adapters):
    write_peft(tmp_path / "x", adapters["x"])
    back = read_peft(tmp_path / "x")
    assert back["r"] == 4 and back["alpha"] == 8.0
    assert set(back["weights"]) == set(adapters["x"]["weights"])
    for k, (A, B) in adapters["x"]["weights"].items():
        assert torch.equal(back["weights"][k][0], A)
        assert torch.equal(back["weights"][k][1], B)


def test_rank_above_bank_is_refused(adapters):
    m = tiny_runner()
    bank = LoRABank(m.model, max_adapters=2, max_rank=2)
    with pytest.raises(ValueError, match="rank 4"):
        bank.load("x", adapters["x"])


def test_unload_waits_for_in_flight_requests(adapters):
    from server.paged_exec import PagedBatchState

    m, bank = _with_bank(adapters)
    solo = _run(_merged_runner(adapters["x"]), [_req(0, PROMPTS[0])])[0]
    st = PagedBatchState(m, num_blocks=64, block_size=4)
    r = _req(0, PROMPTS[0], "x")
    st.add([r])
    slot = bank.slots["x"]
    for _ in range(3):
        st.step()
    bank.unload("x")  # mid-flight: the slot must survive until r finishes
    assert "x" not in bank.names()
    # a hot load meanwhile takes a different slot, not the draining one
    bank.load("z", adapters["y"])
    while st.size:
        done = sorted(st.step())
        if done:
            st.evict(done)
    assert r.output_tokens == solo
    assert "x" not in bank.slots and bank.refs[slot] == 0
    assert bank.slots["z"] != slot
    assert all(lin.A[slot].abs().sum() == 0 for lin in bank.layers.values())
    assert not bank.has("x") and bank.has("z")


def test_service_routes_model_field_to_adapter(tmp_path, adapters):
    from server.service import InferenceService, make_handler

    write_peft(tmp_path / "x", adapters["x"])
    m = tiny_runner()
    svc = InferenceService(
        m, engine="paged", max_batch=4, num_blocks=64, loras={"x": str(tmp_path / "x")}
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]

    def call(method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request(method, path, json.dumps(body) if body is not None else None)
        r = c.getresponse()
        data = json.loads(r.read() or b"null")
        c.close()
        return r.status, data

    try:
        st, models = call("GET", "/v1/models")
        ids = [d["id"] for d in models["data"]]
        assert ids == ["tiny-qwen2", "x"]
        body = {"prompt": PROMPTS[1], "max_tokens": N, "ignore_eos": True}
        st, base = call("POST", "/v1/completions", body)
        st, lx = call("POST", "/v1/completions", {**body, "model": "x"})
        assert st == 200 and lx["model"] == "x"
        ref = _run(_merged_runner(adapters["x"]), [_req(0, PROMPTS[1])])[0]
        assert lx["choices"][0]["text"] == m.decode_text(ref)
        assert base["choices"][0]["text"] != lx["choices"][0]["text"]
        st, err = call("POST", "/v1/completions", {**body, "model": "nope"})
        assert st == 404 and err["error"]["type"] == "model_not_found"
        # admin endpoints are off unless asked for
        st, _ = call("POST", "/v1/adapters", {"name": "y", "path": "/tmp"})
        assert st == 404
    finally:
        httpd.shutdown()
        svc.stop()


def test_admin_hot_load_and_unload(tmp_path, adapters):
    from server.service import InferenceService, make_handler

    write_peft(tmp_path / "y", adapters["y"])
    m = tiny_runner()
    svc = InferenceService(
        m, engine="paged", max_batch=4, num_blocks=64, max_loras=2, lora_admin=True
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]

    def call(method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request(method, path, json.dumps(body) if body is not None else None)
        r = c.getresponse()
        data = json.loads(r.read() or b"null")
        c.close()
        return r.status, data

    try:
        st, _ = call("POST", "/v1/adapters", {"name": "y", "path": str(tmp_path / "y")})
        assert st == 200
        body = {"prompt": PROMPTS[2], "max_tokens": N, "ignore_eos": True, "model": "y"}
        st, out = call("POST", "/v1/completions", body)
        ref = _run(_merged_runner(adapters["y"]), [_req(0, PROMPTS[2])])[0]
        assert st == 200 and out["choices"][0]["text"] == m.decode_text(ref)
        st, _ = call("DELETE", "/v1/adapters/y")
        assert st == 200
        st, _ = call("POST", "/v1/completions", body)
        assert st == 404
        # the public handler never exposes admin
        from server.public_limits import PublicLimits

        pub = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc, PublicLimits()))
        threading.Thread(target=pub.serve_forever, daemon=True).start()
        c = http.client.HTTPConnection("127.0.0.1", pub.server_address[1], timeout=10)
        c.request("POST", "/v1/adapters", json.dumps({"name": "q", "path": "/"}))
        assert c.getresponse().status == 404
        pub.shutdown()
    finally:
        httpd.shutdown()
        svc.stop()


def test_a_load_during_an_apply_gets_its_own_slot(adapters, monkeypatch):
    """apply_pending takes the queued loads out of pending and records their
    slots; a load() from another thread in between saw the slot in neither
    and took it again (two names, one adapter's weights). The load must wait
    for the apply, then pick another slot."""
    m = tiny_runner()
    bank = LoRABank(m.model, max_adapters=4, max_rank=8)
    bank.load("x", adapters["x"])
    real = bank._set_scale
    side = []

    def mid_apply(slot, value):
        if not side:  # once, from inside the first apply
            t = threading.Thread(target=bank.load, args=("z", adapters["y"]))
            side.append(t)
            t.start()
            t.join(timeout=0.5)  # blocked on the bank's lock, or done
        real(slot, value)

    monkeypatch.setattr(bank, "_set_scale", mid_apply)
    bank.apply_pending()
    side[0].join(timeout=10)
    assert not side[0].is_alive()
    bank.apply_pending()
    assert set(bank.slots) == {"x", "z"}
    assert bank.slots["x"] != bank.slots["z"]
    A, _ = adapters["x"]["weights"][(0, "q_proj")]
    assert torch.equal(bank.layers[(0, "q_proj")].A[bank.slots["x"], :4], A)


def test_rows_outside_the_bank_are_refused(adapters):
    _, bank = _with_bank(adapters)
    bank.set_rows([0, 4])  # max_adapters 4: slots 0..4
    with pytest.raises(ValueError, match="outside"):
        bank.set_rows([0, 5])
    with pytest.raises(ValueError, match="outside"):
        bank.set_rows([-1])


def test_the_bank_reads_the_kernel_flag_from_the_environment(monkeypatch):
    monkeypatch.setenv("NANOSERVE_LORA_KERNEL", "1")
    assert LoRABank(tiny_runner().model, max_adapters=2, max_rank=4).kernel is True
    on = LoRABank(tiny_runner().model, max_adapters=2, max_rank=4, kernel=False)
    assert on.kernel is False  # an explicit argument wins
    monkeypatch.setenv("NANOSERVE_LORA_KERNEL", "0")
    assert LoRABank(tiny_runner().model, max_adapters=2, max_rank=4).kernel is False


def test_an_unload_of_a_queued_load_lands_it_then_removes_it(adapters):
    """names() lists a queued load, so unload() accepts it (a server's admin
    thread, or the study's load thread, can get there before the engine has
    applied the load); applied in order, the load lands and is removed."""
    m = tiny_runner()
    bank = LoRABank(m.model, max_adapters=4, max_rank=8)
    bank.load("x", adapters["x"])
    assert bank.names() == ["x"]
    bank.unload("x")
    bank.apply_pending()
    assert "x" not in bank.slots and bank.names() == []
    with pytest.raises(KeyError):
        bank.unload("x")
    with pytest.raises(KeyError):
        bank.unload("never")
