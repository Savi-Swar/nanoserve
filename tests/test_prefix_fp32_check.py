"""bench/prefix_fp32_check.py on the tiny CPU model: a batch of prefix-cache
hits equals the state with no cache, and the hits do come from the cache."""

from bench.prefix_fp32_check import cell
from tests.tiny import tiny_runner

PREAMBLE = "You are a careful assistant. " * 6  # 174 bytes: over the 128-token floor


def test_batched_hits_equal_the_no_cache_state_on_the_tiny_model():
    m = tiny_runner()
    ids = [m.encode(PREAMBLE + q) for q in ("Why is the sky blue?", "abc", "Count.")]
    c = cell(m, ids, m.encode(PREAMBLE + "Hello."), 12)
    assert c["rows_equal"] == 3
    assert c["first_diffs"] == [None] * 3
    # every row reused whole blocks of the preamble, so the cached path ran
    assert all(n >= 128 for n in c["cached_tokens"])
    assert all(len(t) == 12 for t in c["ref_tokens"])


def test_without_a_seeded_preamble_nothing_is_cached():
    m = tiny_runner()
    ids = [m.encode(PREAMBLE + "abc")]
    c = cell(m, ids, m.encode("unrelated"), 4)
    assert c["cached_tokens"] == [0]
    assert c["rows_equal"] == 1
