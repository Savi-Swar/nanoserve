"""CUDA-graph buckets cover every batch size up to --max-batch."""

import pytest

from server.engine import graph_buckets_for


@pytest.mark.parametrize(
    "max_batch,want",
    [
        (1, [1]),
        (4, [1, 2, 4]),
        (16, [1, 2, 4, 8, 16]),
        (24, [1, 2, 4, 8, 16, 24]),
        (32, [1, 2, 4, 8, 16, 32]),
        (64, [1, 2, 4, 8, 16, 32, 64]),
    ],
)
def test_buckets_reach_max_batch(max_batch, want):
    assert graph_buckets_for(max_batch) == want


def test_every_batch_size_has_a_bucket():
    for mb in range(1, 70):
        bs = graph_buckets_for(mb)
        assert all(any(b >= B for b in bs) for B in range(1, mb + 1))
