"""GraphedDecode.step's pad rows (server/kernels/graph_step.py), no GPU.

A bucket's pad rows write KV at slot tables[row][lens // bs]. When a row
that held a live sequence in one step becomes a pad row in the next (the
batch shrank inside a bucket, or spec_graph's verify step took fewer
virtual rows), its table must go back to the scratch block, or its write
lands at position 1 of a live sequence. On a T4 this corrupted spec_graph's
KV at batch 4 (results/spec_check_t4_spec.json, before the fix).
"""

from __future__ import annotations

import torch

from server.kernels.graph_step import GraphedDecode

SCRATCH = 9


class _Graph:
    def __init__(self):
        self.replays = 0

    def replay(self):
        self.replays += 1


def _graphed(buckets=(1, 4, 8), cap=6, verify_attn=False):
    g = object.__new__(GraphedDecode)  # buffers only, no capture
    g.bs, g.cap, g.buckets, g.scratch_block = 16, cap, list(buckets), SCRATCH
    Bm = max(buckets)
    g.verify_attn = verify_attn
    g.seg = torch.ones(Bm, dtype=torch.long)
    g.tok = torch.zeros(Bm, 1, dtype=torch.long)
    g.pos = torch.zeros(Bm, 1, dtype=torch.long)
    g.tables = torch.full((Bm, cap), SCRATCH, dtype=torch.long)
    g.lens = torch.ones(Bm, dtype=torch.long)
    g.graphs = {b: _Graph() for b in buckets}
    g.out = {b: torch.zeros(b, 1, 5) for b in buckets}
    return g


def _step(g, B, tables, lens):
    tok = torch.arange(B).view(B, 1)
    return g.step(B, tok, lens.view(B, 1), tables, lens)


def test_pad_rows_go_back_to_the_scratch_block_when_the_batch_shrinks():
    g = _graphed()
    live = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]])
    _step(g, 4, live, torch.tensor([20, 21, 22, 23]))
    assert g.graphs[4].replays == 1
    # three rows now: row 3 pads the bucket of 4 and must not point at 6, 7
    _step(g, 3, live[:3], torch.tensor([21, 22, 23]))
    assert g.graphs[4].replays == 2
    assert g.tables[3].tolist() == [SCRATCH] * g.cap
    assert int(g.lens[3]) == 1
    # the pad row's write slot is in the scratch block
    slot = int(g.tables[3, int(g.lens[3]) // g.bs]) * g.bs + int(g.lens[3]) % g.bs
    assert slot // g.bs == SCRATCH
    # live rows keep their tables
    assert g.tables[:3, :2].tolist() == live[:3].tolist()


def test_a_full_bucket_touches_no_pad_row():
    g = _graphed()
    g.tables[5].fill_(3)  # beyond the bucket: not this step's business
    _step(g, 4, torch.tensor([[0], [1], [2], [3]]), torch.tensor([1, 2, 3, 4]))
    assert g.tables[5].tolist() == [3] * g.cap


def test_pad_rows_become_one_row_segments_again_under_verify_attention():
    """A row that started a segment (count 4) and is a pad row next step
    must go back to count 1, or its program would read four rows' queries
    and write four rows' outputs, past the live batch."""
    g = _graphed(verify_attn=True)
    live = torch.tensor([[0, 1]] * 4 + [[2, 3]] * 4)
    lens = torch.tensor([20, 21, 22, 23, 30, 31, 32, 33])
    seg = torch.tensor([4, 0, 0, 0, 4, 0, 0, 0])
    tok = torch.arange(8).view(8, 1)
    g.step(8, tok, lens.view(8, 1), live, lens, seg=seg)
    assert g.seg.tolist() == seg.tolist()
    # five rows in the bucket of 8: rows 5..7 pad; row 4 keeps the new count
    seg5 = torch.tensor([4, 0, 0, 0, 1])
    g.step(5, tok[:5], lens[:5].view(5, 1), live[:5], lens[:5], seg=seg5)
    assert g.seg.tolist() == [4, 0, 0, 0, 1, 1, 1, 1]
    # a plain step without counts: every row its own segment
    g.step(3, tok[:3], lens[:3].view(3, 1), live[:3], lens[:3])
    assert g.seg[:4].tolist() == [1, 1, 1, 1]


class _Rotary:
    def __call__(self, x, pos):
        B = x.shape[0]
        cos = pos.to(torch.float32).view(B, 1, 1).expand(B, 1, 2)
        return cos, -cos


def _pipeline(buckets=(1, 4, 8), cap=6):
    from server.kernels.pp_graphs import StagePipelineGraphs

    g = object.__new__(StagePipelineGraphs)  # buffers only, no capture
    g.buckets, g.cap, g.scratch_block = list(buckets), cap, SCRATCH
    g.d0 = g.d1 = "cpu"
    g.dt = torch.float32
    Bm = max(buckets)

    def statics():
        return {
            "tok": torch.zeros(Bm, 1, dtype=torch.long),
            "pos": torch.zeros(Bm, 1, dtype=torch.long),
            "tables": torch.full((Bm, cap), SCRATCH, dtype=torch.long),
            "lens": torch.ones(Bm, dtype=torch.long),
        }

    g.s0, g.s1 = statics(), statics()
    g.rotary = _Rotary()
    g._rope_x = torch.zeros(1, 1)
    for name in ("cos0", "sin0", "cos1", "sin1"):
        setattr(g, name, torch.zeros(Bm, 1, 2))
    g.hid1 = torch.zeros(Bm, 1, 3)
    g.g0 = {b: _Graph() for b in buckets}
    g.g1 = {b: _Graph() for b in buckets}
    g.out0 = {b: torch.zeros(b, 1, 3) for b in buckets}
    g.out1 = {b: torch.zeros(b, 1, 5) for b in buckets}
    return g


def test_pipeline_pad_rows_go_back_to_the_scratch_block_in_step_and_fill():
    live = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]])
    for call in ("step", "fill"):
        g = _pipeline()
        for B in (4, 3):
            lens = torch.arange(20, 20 + B)
            getattr(g, call)(
                B, torch.arange(B).view(B, 1), lens.view(B, 1), live[:B], lens
            )
        for s in (g.s0, g.s1):
            assert s["tables"][3].tolist() == [SCRATCH] * g.cap, call
            assert int(s["lens"][3]) == 1, call
            assert s["tables"][:3, :2].tolist() == live[:3].tolist(), call
